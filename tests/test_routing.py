import json
import os
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
from pydantic import ValidationError

from generation import ProviderError, generate_answer
from inference_orchestrator import InferenceError, InferenceOrchestrator
from routing.decision import DecisionEngine
from routing.eligibility import Availability
from routing.registry import Benchmark, RoutingConfig, default_models, load_config
from routing.scoring import Preferences, Preset, Weights, weighted_score
from routing.types import DIFFICULTIES, Difficulty, Prediction, Provider, Route


def prediction(difficulty=Difficulty.EASY, confidence=0.98):
    return Prediction(
        label_id=DIFFICULTIES.index(difficulty),
        label=difficulty,
        confidence=confidence,
        probabilities={
            label: confidence if label == difficulty else (1 - confidence) / 2
            for label in DIFFICULTIES
        },
    )


def config(with_benchmarks=False, **options):
    models = default_models(date(2026, 12, 27))
    if with_benchmarks:
        # Synthetic data exercises the formula without supplying runtime benchmarks.
        for difficulty, quality, latency in zip(DIFFICULTIES, (0.68, 0.82, 0.96), (400, 100, 4000), strict=True):
            models[difficulty].benchmark = Benchmark(
                quality_by_difficulty={Difficulty.EASY: quality, Difficulty.MEDIUM: 0.7, Difficulty.HARD: 0.6},
                average_latency_ms=latency,
                p95_latency_ms=latency + 20,
                tokens_per_second=100,
                sample_size=10,
                source="Synthetic test fixture",
            )
    return RoutingConfig(models=models, **options)


class DecisionTests(unittest.TestCase):
    def decide(self, engine=None, *, reading=None, preferences=None, keys=None, availability=None, tokens=25, capabilities=None):
        return (engine or DecisionEngine(config())).decide(
            reading or prediction(), tokens, preferences,
            {Provider.GROQ, Provider.GEMINI} if keys is None else keys,
            {"text"} if capabilities is None else capabilities,
            availability or {},
        )

    def test_classification_floors(self):
        for label, tier in zip(DIFFICULTIES, ("low", "medium", "high"), strict=True):
            with self.subTest(label=label):
                result = self.decide(reading=prediction(label))
                self.assertEqual(result.selected_model.tier, tier)
                self.assertEqual(len(result.eligible_candidates), 3 - DIFFICULTIES.index(label))

    def test_preference_can_change_benchmark_winner(self):
        engine = DecisionEngine(config(with_benchmarks=True))
        cases = {
            Preset.BALANCED: Provider.GROQ,
            Preset.BEST_QUALITY: Provider.GEMINI,
            Preset.FASTEST: Provider.GROQ,
            Preset.LOWEST_COST: Provider.OLLAMA,
        }
        for preset, provider in cases.items():
            with self.subTest(preset=preset):
                result = self.decide(engine, preferences=Preferences(preset=preset))
                self.assertEqual(result.selected_model.provider, provider)
                self.assertEqual(result.method, "benchmark")
                self.assertEqual(result.selected_score, result.eligible_candidates[0].score)
                self.assertEqual(result.fallback_ranking, [item.route for item in result.eligible_candidates[1:]])

    def test_custom_weights_are_normalized_and_validated(self):
        result = self.decide(preferences=Preferences(preset=Preset.CUSTOM, weights=Weights(quality=8, latency=1, cost=1)))
        self.assertEqual(result.preferences.weights.model_dump(), {"quality": 0.8, "latency": 0.1, "cost": 0.1})
        self.assertEqual(result.selected_model.tier, "high")
        for invalid in ((0, 0, 0), (-1, 1, 1), (float("inf"), 1, 1)):
            with self.assertRaises(ValidationError):
                Weights(quality=invalid[0], latency=invalid[1], cost=invalid[2])
        with self.assertRaises(ValidationError):
            Preferences(preset=Preset.CUSTOM)
        huge = Weights(quality=1e308, latency=1e308, cost=1e308).normalized()
        self.assertAlmostEqual(huge.quality + huge.latency + huge.cost, 1)

    def test_uncertain_classification_raises_floor_without_downgrading_hard(self):
        result = self.decide(reading=prediction(confidence=0.60))
        self.assertEqual(result.minimum_difficulty, Difficulty.MEDIUM)
        self.assertEqual(result.selected_model.tier, "medium")
        self.assertIn("below 75%", result.explanation)
        hard = self.decide(reading=prediction(Difficulty.HARD, 0.51))
        self.assertEqual(hard.minimum_difficulty, Difficulty.HARD)

    def test_missing_benchmarks_use_explicit_fallback(self):
        result = self.decide()
        self.assertEqual(result.method, "rule_based")
        self.assertEqual(result.selected_model.provider, Provider.OLLAMA)
        self.assertIsNone(result.selected_score)
        self.assertEqual(result.eligible_candidates[0].missing_metrics, ["quality", "latency"])
        self.assertIsNone(result.eligible_candidates[0].metrics.local_compute_cost_usd)
        self.assertEqual(result.eligible_candidates[0].metrics.cost_basis, "api_only")
        self.assertGreater(result.eligible_candidates[1].metrics.estimated_cost_usd, 0)

    def test_local_compute_and_api_cost_are_reported_separately(self):
        settings = config()
        settings.models[Difficulty.EASY].local_compute_usd_per_request = 0.0015
        metrics = self.decide(DecisionEngine(settings)).eligible_candidates[0].metrics
        self.assertEqual(metrics.api_cost_usd, 0.0)
        self.assertEqual(metrics.local_compute_cost_usd, 0.0015)
        self.assertEqual(metrics.cost_basis, "api_plus_local_compute")
        self.assertAlmostEqual(metrics.normalized_cost, 0.15)

    def test_unavailable_rate_limited_and_keyless_candidates_are_excluded(self):
        result = self.decide(
            keys={Provider.GROQ},
            availability={Provider.OLLAMA: Availability.PROVIDER_UNAVAILABLE, Provider.GROQ: Availability.RATE_LIMIT},
        )
        self.assertIsNone(result.selected_model)
        self.assertEqual(
            {item.route.provider: [reason.code for reason in item.exclusions] for item in result.excluded_models},
            {Provider.OLLAMA: ["provider_unavailable"], Provider.GROQ: ["rate_limit"], Provider.GEMINI: ["key_required"]},
        )

    def test_context_window_reserves_output_and_capabilities_filter(self):
        result = self.decide(tokens=2049)
        self.assertEqual(result.selected_model.provider, Provider.GROQ)
        self.assertEqual(result.excluded_models[0].exclusions[0].code, "context_window")
        settings = config()
        settings.models[Difficulty.HARD].capabilities = frozenset({"text", "structured_json"})
        result = self.decide(DecisionEngine(settings), capabilities={"text", "structured_json"})
        self.assertEqual(result.selected_model.provider, Provider.GEMINI)

    def test_weighted_score_and_calibration(self):
        weights = Weights(quality=0.5, latency=0.25, cost=0.25)
        self.assertAlmostEqual(weighted_score(weights, 0.8, 0.2, 0.1)[0], 0.325)
        self.assertEqual(weighted_score(weights, 0.8, None, 0.1), (None, ["latency"]))
        self.assertEqual(weighted_score(Weights(quality=0, latency=0, cost=1), None, None, 0.1), (-0.1, []))
        result = self.decide(
            DecisionEngine(config(with_benchmarks=True, probability_temperature=1.2)),
            reading=prediction(confidence=0.8),
        )
        local = next(item for item in result.eligible_candidates if item.route.provider == Provider.OLLAMA)
        self.assertTrue(result.probabilities_calibrated)
        self.assertAlmostEqual(local.metrics.quality, 0.8 * 0.68 + 0.1 * 0.7 + 0.1 * 0.6)
        self.assertAlmostEqual(local.metrics.normalized_latency, 0.04)

    def test_configured_model_ids_do_not_inherit_unverified_default_prices(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "routing.json"
            path.write_text(json.dumps({"presets": {"balanced": {"quality": 6, "latency": 2, "cost": 2}}}), encoding="utf-8")
            with patch.dict(os.environ, {"CORTEX_ROUTING_CONFIG": str(path), "CORTEX_GEMINI_MODEL": "alternate-model"}):
                settings = load_config()
        self.assertEqual(settings.models[Difficulty.HARD].model, "alternate-model")
        self.assertIsNone(settings.models[Difficulty.HARD].pricing)
        self.assertAlmostEqual(settings.apply_preferences(None).weights.quality, 0.6)


class OrchestratorTests(unittest.TestCase):
    def run_request(self, difficulty=Difficulty.EASY, **settings):
        classifier = Mock()
        classifier.predict.return_value = prediction(difficulty)
        orchestrator = InferenceOrchestrator(classifier, DecisionEngine(config(**settings)))
        return orchestrator.answer("A prompt", None, {Provider.GROQ: "test-groq", Provider.GEMINI: "test-gemini"}, {"text"})

    @patch("inference_orchestrator.ollama_availability", return_value=Availability.AVAILABLE)
    @patch("inference_orchestrator.generate_answer", side_effect=[ProviderError(429, "rate_limit", "Limited.", 20), "Answer"])
    def test_rate_limit_falls_back_in_rank_order(self, generate, _availability):
        response = self.run_request()
        self.assertEqual(response.route.provider, Provider.GROQ)
        self.assertEqual(response.decision.selected_model, response.route)
        self.assertEqual([attempt.status for attempt in response.attempts], ["failed", "answered"])
        self.assertEqual(response.attempts[0].retry_after_seconds, 20)
        self.assertIsNone(generate.call_args_list[0].args[2])
        self.assertEqual(generate.call_args_list[1].args[2], "test-groq")

    @patch("inference_orchestrator.generate_answer", side_effect=ProviderError(401, "key_rejected", "Key rejected."))
    def test_invalid_credentials_stop_without_fallback(self, generate):
        with self.assertRaises(InferenceError) as raised:
            self.run_request(Difficulty.MEDIUM)
        self.assertEqual(raised.exception.error.code, "key_rejected")
        self.assertIsNone(raised.exception.detail["decision"].selected_model)
        generate.assert_called_once()

    @patch("inference_orchestrator.ollama_availability", return_value=Availability.AVAILABLE)
    @patch("inference_orchestrator.generate_answer", side_effect=ProviderError(504, "provider_timeout", "Timed out."))
    def test_attempts_are_bounded(self, generate, _availability):
        with self.assertRaises(InferenceError) as raised:
            self.run_request(max_attempts=2)
        self.assertEqual(raised.exception.error.code, "fallback_exhausted")
        self.assertEqual(len(raised.exception.detail["attempts"]), 2)
        self.assertEqual(generate.call_count, 2)

    @patch("generation.httpx.post", return_value=httpx.Response(200, json={"message": {"content": "Result"}}))
    def test_adapter_enforces_ollama_context_and_output_budget(self, post):
        route = Route(tier="low", provider=Provider.OLLAMA, model="gemma3:270m")
        self.assertEqual(generate_answer(route, "A prompt", None, output_budget=512, context_window=4096, timeout=10), "Result")
        self.assertEqual(post.call_args.kwargs["json"]["options"], {"num_ctx": 4096, "num_predict": 512})


if __name__ == "__main__":
    unittest.main()
