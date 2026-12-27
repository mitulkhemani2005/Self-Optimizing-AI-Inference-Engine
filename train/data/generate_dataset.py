#!/usr/bin/env python3
"""Build Cortex's synthetic prompt difficulty corpus deterministically."""
import csv, json, random, re, hashlib, sys
from pathlib import Path
from collections import Counter, defaultdict

SEED = 20261228
ROOT = Path(__file__).resolve().parent
LABELS = ("easy","medium","hard")
LABEL_IDS = dict(zip(LABELS, range(3)))
# Each domain shares the same subject pool across all difficulty levels.
# Subjects are split before any prompt variations are built.
DOMAINS = {}
def domain(name, subjects, easy, medium, hard):
    DOMAINS[name] = {
        "topics": [v.strip() for v in subjects.split("|")],
        "easy": easy.strip().splitlines(),
        "medium": medium.strip().splitlines(),
        "hard": hard.strip().splitlines(),
    }

domain("general_knowledge", """photosynthesis|the solar system|the water cycle|the Indian Constitution|the Silk Road|the United Nations|plate tectonics|the greenhouse effect|the monsoon|ocean currents|the periodic table|the metric system|the internet|the printing press|the Industrial Revolution|renewable energy|the human circulatory system|the digestive system|electric circuits|gravity|the International Space Station|the World Health Organization|biodiversity|public libraries|the Indian railway network|the Gregorian calendar|time zones|the banking system|democracy|the postal system""",
"""What is {x}?
Define {x}.
Give one basic fact about {x}.
State the main purpose of {x}.
Explain {x} in one sentence.
Name a common example related to {x}.""",
"""Explain how {x} works using an everyday analogy and two examples.
Compare two common interpretations of {x} and explain when each is relevant.
Create a short lesson about {x} with a simple check-for-understanding question.
Explain three causes or components relevant to {x} and how they connect.
Debunk a common misconception about {x} and provide a clear explanation.
Write an accessible FAQ about {x} for a curious secondary-school student.""",
"""Evaluate competing explanations of {x}, distinguish assumptions from evidence, and identify what could falsify each explanation.
Create a multi-disciplinary research framework for studying {x}, with measurable hypotheses, data limitations, and alternative interpretations.
Trace how a change in one component of {x} can propagate through the system; compare scenarios and account for feedback loops.
Design a rigorous method for evaluating the effects of an intervention related to {x}, including confounding and sensitivity checks.
Construct a detailed argument about {x} that reconciles conflicting evidence and explicitly addresses counterarguments.
Develop a causal model for {x}, distinguish correlation from causation, and propose ways to validate the model.""")

domain("software_programming", """Python dictionaries|Python generators|JavaScript promises|TypeScript interfaces|C++ vectors|Java collections|SQL joins|binary search|breadth-first search|regular expressions|REST APIs|FastAPI routes|Express middleware|React state|Git branches|unit tests|sorting algorithms|JSON parsing|file uploads|webhooks|Python decorators|error handling|linked lists|hash maps|async functions|database indexes|API pagination|caching|dependency injection|web sockets""",
"""Define {x} in programming.
What is one use of {x}?
Show the basic syntax or interface for {x}.
Explain {x} in two sentences.
Give a minimal example of {x}.
What does the term {x} mean?""",
"""Write a small working example demonstrating {x}, with input validation and straightforward comments.
Explain two common bugs involving {x} and show how to fix them.
Implement a typical use case of {x} and add three unit tests.
Compare alternative ways to use {x} in a small application, including time or space tradeoffs.
Refactor a simple example using {x} for readability and maintainability, explaining the changes.
Create a beginner-friendly coding exercise for {x} with a solution and explanation.""",
"""Design a production-grade service using {x} while addressing concurrency, retries, failure recovery, observability, and performance tests.
Analyze a hard-to-reproduce race condition involving {x}; propose instrumentation, a root-cause investigation, and a robust fix.
Develop a migration plan for an existing application relying on {x} with backward compatibility, staged rollout, rollback, and regression testing.
Construct an implementation involving {x} under strict memory and latency constraints, justify algorithmic choices, and analyze worst-case behavior.
Design robust interfaces for a distributed application that uses {x}, including idempotency, consistency tradeoffs, and failure modes.
Given a hypothetical legacy codebase centered on {x}, propose a secure refactor, dependency boundaries, automated tests, and a measurable acceptance plan.""")

domain("data_analytics", """hotel bookings|retail sales|customer churn|website traffic|lead conversion|marketing campaigns|delivery delays|support tickets|inventory turnover|employee attendance|subscription renewals|online payments|electricity consumption|restaurant orders|loan applications|product reviews|app sessions|student attendance|monthly revenue|warehouse shipments|advertising impressions|ride demand|insurance claims|purchase returns|survey responses|supplier performance|training outcomes|operating expenses|production defects|customer cohorts""",
"""What metric could describe {x}?
Define a count for {x}.
Suggest one chart for {x}.
What does a monthly trend in {x} mean?
Name one column to record for {x}.
Give a simple KPI related to {x}.""",
"""Propose a dashboard for {x} with five relevant metrics, filters, and appropriate chart choices.
Outline how to clean a CSV containing {x}, handle missing values, and summarize the results.
Write an SQL aggregation approach for {x} by month and category, explaining the grouping.
Describe a cohort analysis for {x}, including segmentation and how to interpret the output.
Explain how to calculate and present a percentage change in {x}, including a small worked example.
Create a basic exploratory analysis plan for {x} that includes data quality checks and visualizations.""",
"""Build an end-to-end causal analysis strategy for {x}, accounting for selection bias, seasonality, missing data, and robustness checks.
Design a reliable analytics pipeline for {x} with incremental updates, late-arriving events, reconciliation, data contracts, and monitoring.
Construct an evaluation plan to distinguish changes in {x} caused by an intervention from background trends, including identification assumptions.
Design a multi-level forecasting and attribution approach for {x}, with uncertainty estimates, backtesting, leakage prevention, and decision thresholds.
Investigate contradictory metric movements in {x} by defining competing hypotheses, diagnostic queries, and tests to establish the root cause.
Specify an analytics system for {x} that supports consistent metrics across multiple teams, row-level permissions, data validation, and auditability.""")

domain("machine_learning", """sentiment classification|image recognition|fraud detection|document retrieval|text embeddings|recommendation systems|speech recognition|object detection|time-series prediction|anomaly detection|customer segmentation|topic modeling|loan default prediction|question answering|machine translation|named entity recognition|semantic search|demand forecasting|medical image classification|defect detection|spam detection|model calibration|ranking systems|intent classification|model distillation|federated learning|retrieval augmented generation|text summarization|traffic prediction|handwriting recognition""",
"""Define {x}.
What is a typical application of {x}?
Name one metric used for {x}.
Give a basic example of {x}.
Explain {x} without technical jargon.
Does {x} generally involve data? Explain briefly.""",
"""Outline how to train and evaluate a baseline for {x}, including data preprocessing and metrics.
Compare two standard algorithms suitable for {x} and explain their tradeoffs.
Write a small Python workflow for {x} using a standard library and a train-test split.
Explain how class imbalance or data quality could affect {x} and suggest practical remedies.
Design a basic error analysis for {x}, using representative failure examples and metrics.
Describe how to prepare an experiment report for {x}, including baseline and validation results.""",
"""Design an end-to-end production ML architecture for {x}, including leakage-safe evaluation, model calibration, drift detection, and safe rollout.
Develop a multi-objective experimental plan for {x} that optimizes accuracy, latency, memory, and inference cost under explicit constraints.
Diagnose a scenario where offline metrics for {x} improve but live outcomes degrade; propose causal hypotheses, monitoring, and validation experiments.
Create a statistically rigorous evaluation protocol for {x} across heterogeneous populations, distribution shifts, rare events, and uncertainty.
Propose a model routing and fallback system for {x}, including confidence thresholds, quality estimation, capacity constraints, and feedback loops.
Develop a reproducible research plan for {x}, including competing baselines, ablation studies, synthetic failure cases, and significance testing.""")

domain("systems_and_cloud", """load balancing|distributed caching|event queues|message brokers|object storage|container orchestration|serverless functions|API gateways|relational databases|document databases|service discovery|CI pipelines|deployment pipelines|database replication|rate limiting|distributed tracing|logging systems|reverse proxies|batch processing|stream processing|cloud networking|autoscaling|identity management|backup systems|feature stores|secrets management|health checks|data replication|job scheduling|GPU inference""",
"""What is {x}?
Give one purpose of {x}.
Describe {x} in plain English.
Name an example of {x}.
Why do software teams use {x}?
Define {x} in a single sentence.""",
"""Explain how {x} works in a small web application with a simple architecture.
Compare two approaches to {x} and explain which fits a modest workload.
Create a basic deployment checklist for using {x} in a development environment.
Describe how to configure and test {x} for a small service, including common errors.
Explain the operational metrics that matter for {x} and suggest basic alerts.
Draw a simple request or data flow involving {x} and explain each step.""",
"""Design a multi-region architecture for {x} with latency and availability objectives, disaster recovery, consistency choices, and cost tradeoffs.
Investigate a cascading production failure involving {x}, design a forensic timeline, and propose mitigations with measurable verification.
Develop a zero-downtime migration strategy for {x} that addresses version compatibility, data integrity, monitoring, and rollback.
Architect a workload using {x} across bursty demand and capacity limits, derive scaling rules, and design realistic load tests.
Create a threat model and security architecture for {x}, with access boundaries, audit logging, operational failure paths, and incident response.
Compare architectural alternatives for {x} under conflicting reliability, latency, compliance, and cost constraints, then justify a decision.""")

domain("writing_communication", """a job application|an internship inquiry|a project update|a meeting invitation|a product announcement|a customer apology|a follow-up email|a business proposal|a thank-you note|a sales introduction|a research abstract|a portfolio biography|a newsletter|a team announcement|a hotel guest message|a workshop invitation|a referral request|a resignation notice|a maintenance update|a feedback request|a product description|a professor email|a collaboration request|a customer support reply|a school notice|a meeting summary|a sponsorship inquiry|a feature announcement|a welcome message|a job rejection response""",
"""Give a possible subject line for {x}.
Draft one polite opening sentence for {x}.
Suggest a concise closing line for {x}.
List two appropriate greetings for {x}.
Give a brief title for {x}.
What tone is usually appropriate for {x}?""",
"""Draft {x} in a professional and concise tone, using placeholders for unknown details.
Write two versions of {x}, one formal and one conversational.
Create {x} with a clear opening, key message, and next action.
Revise a hypothetical overly wordy version of {x} to improve clarity and tone.
Draft {x} suitable for both email and a short messaging app.
Write {x} for someone who is unfamiliar with the context and needs a clear explanation.""",
"""Develop a communication strategy centered on {x} for stakeholders with conflicting goals, including tailored messages, escalation criteria, and success measures.
Create a multi-stage campaign around {x} that handles objections, audience segmentation, channel constraints, and measurement.
Plan a sensitive rollout of {x} with legal review, inconsistent audience expectations, reputational risks, and a contingency communication tree.
Construct a persuasive narrative for {x} that balances conflicting evidence and stakeholder interests while remaining accurate and transparent.
Develop an editorial workflow for {x} across multiple teams and languages, including approval gates, version control, tone standards, and evaluation.
Design an experimental strategy to compare alternative versions of {x}, accounting for confounders, sample sizes, ethical constraints, and interpretation.""")

domain("business_operations", """hotel room pricing|supplier selection|customer onboarding|inventory management|appointment scheduling|guest check-in|staff scheduling|restaurant purchasing|order fulfillment|invoice reconciliation|warehouse replenishment|customer retention|business expansion|vendor payments|quality assurance|after-sales support|cash-flow tracking|product launches|lead qualification|sales forecasting|procurement|expense approvals|service delivery|capacity planning|contract renewals|refund processing|event operations|employee onboarding|process documentation|distribution planning""",
"""Define {x} in a business context.
Name one objective of {x}.
What is one metric for {x}?
Explain why {x} matters in a sentence.
Give one example of {x}.
Suggest a basic record to keep for {x}.""",
"""Create a practical checklist for {x} in a small business.
Outline a weekly workflow for {x}, including roles and basic controls.
Suggest five KPIs for {x}, and explain how each would be measured.
Compare two common approaches to {x} for a growing company.
Create a simple spreadsheet-based tracking process for {x}.
Identify common operational bottlenecks in {x} and suggest practical improvements.""",
"""Design an optimization framework for {x} with uncertain demand, capacity constraints, competing objectives, and a sensitivity analysis.
Develop a complete operational redesign for {x}, including systems integration, exception handling, governance, and impact measurement.
Construct a decision framework for {x} across multiple branches with inconsistent data, resource constraints, and risk-adjusted tradeoffs.
Investigate a severe decline in performance around {x} using a hypothesis tree, causal diagnostics, and an intervention plan.
Model scenarios for {x} with multiple interacting business variables, quantify uncertainty, and propose monitoring and decision rules.
Design a scalable operating model for {x} that reconciles automation, human oversight, business continuity, auditability, and customer outcomes.""")

domain("math_statistics", """percentages|ratios|simple interest|compound interest|mean and median|standard deviation|probability|linear equations|quadratic equations|vectors|matrices|derivatives|integrals|limits|confidence intervals|hypothesis testing|correlation|linear regression|sampling|Bayes theorem|permutations|combinations|logarithms|exponential growth|normal distributions|binomial distributions|gradient descent|eigenvalues|expected value|variance""",
"""Define {x}.
Explain the basic meaning of {x}.
Give a simple numerical example of {x}.
State a common formula or rule for {x}.
What is {x} used for?
Describe {x} in plain language.""",
"""Explain {x} with a worked example and show the intermediate calculations.
Create three practice problems about {x}, with step-by-step solutions.
Compare {x} with a closely related concept using a concrete numerical example.
Show how to apply {x} to a realistic business or classroom problem and interpret the result.
Explain common errors when using {x} and how to avoid them.
Derive a standard result involving {x} at an introductory level and verify it with an example.""",
"""Develop a rigorous mathematical argument involving {x}, state assumptions explicitly, examine edge cases, and justify each inference.
Construct a constrained optimization or inference problem involving {x}, derive a solution strategy, and analyze the consequences of assumption violations.
Design a simulation to evaluate the behavior of {x} under alternative data-generating processes, and justify how the results should be interpreted.
Analyze an advanced problem involving {x} with nonstandard assumptions, derive an appropriate method, and assess identifiability and uncertainty.
Compare several mathematically defensible approaches to a problem involving {x}, including proofs or derivations and counterexamples.
Use {x} in a multi-stage model, derive relationships among variables, quantify uncertainty, and examine limiting cases.""")

domain("spreadsheets_sql", """monthly sales reports|attendance sheets|inventory records|customer lists|expense reports|invoice tables|purchase orders|booking records|lead trackers|product catalogs|supplier lists|campaign data|payment records|timesheets|support logs|budget worksheets|survey tables|delivery tracking|returns records|revenue reports|employee rosters|subscription lists|course registrations|call logs|stock movements|discount trackers|order summaries|billing data|training records|project trackers""",
"""Name one useful column in {x}.
Suggest a basic spreadsheet function for {x}.
How can I sort {x} by date?
What is a simple filter for {x}?
Describe how to count rows in {x}.
Suggest one straightforward chart for {x}.""",
"""Build a basic pivot-table plan for {x} grouped by category and month, with appropriate calculations.
Write a SQL query pattern for {x} that aggregates records and handles missing values.
Create a spreadsheet formula workflow that flags duplicates in {x} and summarizes them.
Describe how to join two related tables for {x} without inflating totals, with a simple example.
Design a basic reporting worksheet for {x} using formulas, data validation, and conditional formatting.
Explain how to clean and reconcile {x} using spreadsheet functions and verification totals.""",
"""Design a robust reconciliation pipeline for {x} across multiple sources with duplicates, late updates, key changes, and auditable discrepancy handling.
Optimize a complex analytics query over {x} with window functions, incremental transformations, indexing strategy, and correctness tests.
Specify a data model and versioned metric layer for {x} to prevent inconsistent KPIs across reports and business units.
Create a migration strategy from manually maintained spreadsheets for {x} to a governed database-backed workflow with reconciliation and phased rollout.
Design a scalable reporting system for {x} with historical corrections, access controls, data lineage, and automated quality checks.
Investigate inconsistent aggregates in {x} after multiple joins; derive validation queries to isolate grain mismatches, null behavior, and duplicate keys.""")

domain("product_and_design", """a hotel booking app|a task manager|a personal finance dashboard|a learning platform|a restaurant ordering app|a job search portal|an inventory dashboard|a customer support chatbot|a messaging app|a travel planner|a calendar app|an e-commerce store|a document translator|an invoice manager|a fitness journal|a note-taking app|an online library|a delivery tracker|an event registration site|a portfolio website|a tutoring platform|a survey app|a volunteer portal|a billing portal|an appointment tool|a knowledge base|a photo organizer|a feedback tool|a meeting assistant|a recipe organizer""",
"""Suggest one feature for {x}.
Write a short product tagline for {x}.
Name a typical user of {x}.
Suggest a button label for {x}.
Name one useful screen for {x}.
State the main purpose of {x}.""",
"""Outline an MVP for {x} with a user flow and five core features.
Design a clear onboarding flow for {x}, including empty states and user feedback.
Create three user stories for {x} with testable acceptance criteria.
Compare two navigation designs for {x} and explain user experience tradeoffs.
Propose a simple usability testing plan for {x} and identify success metrics.
Draft a product requirements summary for {x}, including scope and main edge cases.""",
"""Develop a product and technical architecture for {x} with conflicting user needs, accessibility, privacy, failure modes, and measurable delivery milestones.
Design a rigorous validation program for {x} that combines qualitative research, controlled experiments, cohort analysis, and decision criteria.
Create a roadmap for {x} across several markets, addressing localization, infrastructure dependencies, risk, and prioritization under resource constraints.
Rework {x} to support complex permissions and offline synchronization while preserving usability; specify edge cases, data conflicts, and evaluation.
Construct a multi-objective prioritization framework for {x}, incorporating user outcomes, development risk, accessibility, cost, and uncertainty.
Plan a migration of existing users to a major redesign of {x}, with compatibility, adoption measures, experimentation, and a rollback strategy.""")

domain("education", """algebra|cell biology|basic programming|English grammar|digital electronics|computer networks|Indian history|geography|calculus|probability|linear algebra|economics|environmental science|chemistry|physics|signal processing|data structures|database systems|statistics|machine learning|public speaking|academic writing|research methods|project management|robotics|microcontrollers|engineering mathematics|business communication|software testing|financial literacy""",
"""Give a one-sentence definition of {x}.
Name one introductory topic in {x}.
Suggest one beginner exercise for {x}.
What does a student learn in {x}?
List two common terms in {x}.
Give a simple example from {x}.""",
"""Create a 30-minute introductory lesson on {x} with objectives, examples, and a short quiz.
Explain {x} for a beginner with analogies and a few practice questions.
Design a one-week study schedule for {x} with daily goals and revision.
Prepare five conceptual questions about {x} with explanations of the answers.
Outline a small practical project for students learning {x}, with milestones.
Create an exam revision checklist for {x} organized by prerequisite and difficulty.""",
"""Design a semester curriculum for {x} with prerequisite mapping, authentic assessments, multiple learner profiles, and evidence-based evaluation.
Create a diagnostic assessment framework for {x} that models misconceptions, adaptive item selection, fairness, and validation.
Develop an intervention study to evaluate teaching methods for {x}, controlling for prior knowledge, instructor effects, and attrition.
Design a project-based learning program for {x} combining theory, implementation, assessment rubrics, and differentiated instruction.
Build an adaptive tutoring strategy for {x} with mastery estimation, remediation decisions, feedback loops, and measurable outcomes.
Analyze competing approaches to assessing {x}, justify validity and reliability, and propose a multi-stage evaluation protocol.""")

domain("science_engineering", """solar panels|wind turbines|electric motors|batteries|semiconductor devices|radio antennas|temperature sensors|water filtration|heat exchangers|flight control|robotic arms|power converters|digital filters|satellite communications|optical sensors|feedback controllers|wireless networks|thermal insulation|structural beams|fluid pumps|energy storage|microprocessors|signal amplifiers|electric vehicles|sensors for agriculture|smart meters|acoustic measurement|industrial automation|carbon capture|refrigeration systems""",
"""What is the purpose of {x}?
Define {x}.
Name one application of {x}.
Explain the basic function of {x}.
List one component associated with {x}.
What quantity is commonly measured around {x}?""",
"""Explain the operating principle of {x} with a labeled conceptual description.
Compare two common designs of {x}, including practical advantages and limitations.
Create a basic laboratory experiment to demonstrate a principle of {x}, including measurements and expected observations.
Describe how to select suitable specifications for {x} in a small project.
Outline a troubleshooting checklist for common issues affecting {x}.
Explain the relationship between two key physical variables associated with {x}, using a worked example.""",
"""Develop an engineering design optimization for {x}, combining performance models, boundary conditions, tradeoff analysis, and validation experiments.
Construct a reliability analysis for {x} under environmental variability, including failure mechanisms, uncertainty, and acceptance criteria.
Design a control or monitoring framework for {x} that addresses disturbances, stability, sensor error, and robustness testing.
Create a complete system-level integration plan for {x} with interface requirements, safety checks, tolerance analysis, and verification.
Develop a research proposal for improving {x}, with a physical model, experimental controls, parameter estimation, and comparative benchmarks.
Analyze tradeoffs for deploying {x} at scale under energy, cost, material, environmental, and maintenance constraints.""")

domain("everyday_planning", """a weekend trip|a study session|a family gathering|a daily routine|a library visit|a grocery run|a home organization project|a birthday dinner|a volunteer event|a college festival|a work meeting|a home office|a morning commute|a hobby class|a small party|a group outing|a room renovation|a household budget|a cultural visit|a personal project|a semester schedule|a book club|a neighborhood event|a weekend workshop|a packing list|a meal preparation session|a cleaning schedule|a pet care routine|a group study plan|a travel itinerary""",
"""Suggest one item to prepare for {x}.
Give a quick tip for {x}.
Name one thing to consider before {x}.
Suggest a short reminder for {x}.
Give a brief checklist item for {x}.
What is one common goal for {x}?""",
"""Create a practical checklist for {x} with a sensible sequence and time estimates.
Plan {x} within a modest budget and list the key preparation steps.
Make a timetable for {x}, allowing breaks and a little flexibility.
Suggest two alternative plans for {x} if the original plan changes.
Organize {x} for a small group, including responsibilities and a communication plan.
Develop a simple preparation and follow-up plan for {x}.""",
"""Design a detailed decision plan for {x} involving multiple people with conflicting availability, budget and access constraints, including contingency scenarios.
Optimize the schedule and resource allocation for {x} under uncertain delays, explicit priorities, and competing constraints.
Develop a resilient multi-stage coordination plan for {x}, incorporating dependency tracking, risk mitigation, and objectively defined success criteria.
Construct an allocation model for {x} with different preferences, fairness constraints, and uncertainty; compare alternative feasible solutions.
Plan {x} across several locations and schedules, accounting for dependencies, accessibility requirements, limited resources, and backup arrangements.
Create a scenario-based strategy for {x} that adapts to changing constraints, defines decision triggers, and evaluates tradeoffs.""")

domain("finance_concepts", """compound interest|inflation|cash flow|profit margins|working capital|depreciation|financial statements|credit scores|loan amortization|fixed deposits|mutual funds|bonds|asset allocation|insurance premiums|budgeting|financial ratios|portfolio diversification|operating leverage|break-even analysis|discounted cash flow|net present value|internal rate of return|liquidity|credit risk|interest rate risk|currency exchange|capital expenditure|revenue recognition|cost of capital|financial forecasting""",
"""Define {x} as a financial concept.
Give a basic example of {x}.
Explain {x} in plain English.
Name a common metric associated with {x}.
What is the purpose of {x}?
State one basic limitation of {x}.""",
"""Explain {x} using a hypothetical numerical example and state the assumptions.
Compare {x} with a related concept using simple calculations.
Prepare an educational worksheet showing how to calculate or evaluate {x}.
Explain common misunderstandings about {x} and illustrate the correct interpretation.
Describe how an analyst would monitor {x}, including appropriate metrics.
Give a worked example involving {x}, then interpret how changing an assumption affects the result.""",
"""Develop a hypothetical financial risk assessment framework involving {x}, with uncertainty modeling, scenario analysis, and key limitations.
Construct a multi-period financial model involving {x}, explicitly model assumptions, dependencies, and sensitivity to adverse scenarios.
Design a rigorous analysis of {x} with competing valuation or risk assumptions, stress testing, and independent validation.
Compare approaches for modeling {x} under changing economic conditions, accounting for uncertainty, data limitations, and model risk.
Build a hypothetical decision model involving {x} that balances multiple risk constraints and explains sensitivity to correlated inputs.
Create a quantitative research framework for {x}, including data selection, leakage prevention, out-of-sample testing, and interpretation.""")

domain("governance_security", """data privacy|access controls|password policies|consent management|audit logging|vendor assessments|incident reporting|document retention|business continuity|software licensing|data governance|responsible AI|employee training|authentication|backup policies|software updates|change management|risk registers|incident response|third-party integrations|data classification|encryption practices|disaster recovery|security awareness|quality management|compliance monitoring|role-based permissions|access reviews|data minimization|software procurement""",
"""Define {x}.
Name one purpose of {x}.
Explain {x} in plain language.
Give one good practice involving {x}.
What is a basic benefit of {x}?
Suggest one question to ask about {x}.""",
"""Create a practical internal checklist for {x} in a small organization.
Explain how to implement a basic governance process for {x}, with roles and review steps.
Compare two defensible approaches to {x}, highlighting practical limitations.
Draft a simple policy outline for {x}, with responsibilities and escalation guidance.
Describe how to evaluate whether {x} is working using measurable indicators.
Create a staff training outline about {x} with realistic benign examples and a quiz.""",
"""Design a governance architecture for {x} across multiple departments and vendors, with control ownership, exception handling, verification, and traceable decisions.
Analyze a hypothetical control failure involving {x}, construct a root-cause framework, and specify preventive and detective controls.
Develop a risk-based program for {x} involving competing business constraints, evidence collection, independent validation, and remediation milestones.
Create an assurance framework for {x} across a complex system, defining trust boundaries, controls, testing methodology, and residual uncertainty.
Design a phased migration for {x} that preserves operational continuity, includes rollback, and demonstrates control effectiveness.
Construct a decision framework for {x} under overlapping organizational requirements, with documented assumptions, tradeoffs, and governance mechanisms.""")

domain("language_and_text", """English idioms|Hindi vocabulary|formal English|academic vocabulary|business English|technical terminology|sentence structure|punctuation|paragraph organization|email etiquette|plain-language writing|reading comprehension|summarization|translation|transliteration|active voice|passive voice|grammar correction|word choice|synonyms|antonyms|tone of voice|verb tense|prepositions|conjunctions|topic sentences|interview answers|presentation language|professional introductions|story structure""",
"""Explain the meaning of {x}.
Give one example of {x}.
Define {x} briefly.
Suggest a basic exercise about {x}.
Give one useful rule for {x}.
What is the purpose of {x}?""",
"""Create a short interactive practice activity about {x} with answers and explanations.
Explain common mistakes in {x} using before-and-after examples.
Write a short lesson on {x} for a learner who knows basic English.
Compare two common approaches to {x} and show how context changes usage.
Create a small worksheet for practicing {x}, including feedback.
Develop a simple editing checklist for {x}, illustrated with examples.""",
"""Develop a multilingual evaluation framework for {x} that addresses ambiguity, cultural context, annotation disagreement, and error analysis.
Design a curriculum for teaching {x} across learners with different proficiency levels, including diagnostic assessments and adaptive feedback.
Analyze how context and pragmatic intent affect {x}, compare competing linguistic interpretations, and propose validation examples.
Construct a quality assurance protocol for {x} across different document types, balancing consistency, accuracy, and contextual appropriateness.
Create a research study about {x}, with sampling strategy, annotation rules, reliability measures, and limitations.
Design a detailed language-processing workflow for {x} that accounts for ambiguous inputs, domain adaptation, human review, and evaluation.""")

# Additional shared task families make domain alone uninformative.
COMMON = {
"easy": [
"Briefly describe {x}.",
"Tell me one reason someone might learn about {x}.",
"Give a one-line explanation of {x} suitable for a complete beginner.",
"List two familiar examples or uses related to {x}. Do not go into detail.",
"I am making a simple glossary and only have space for a short entry. In at most 20 words, explain {x}.",
"I have a long reading list and don't need a full explanation yet. Just tell me the central idea of {x} in one sentence.",
"Suggest a search term that would help a beginner find information about {x}.",
"What is one common misconception about {x}? Answer briefly.",
],
"medium": [
"Explain {x} with a detailed example and one important limitation.",
"Give a practical guide to understanding or using {x}, with numbered steps and a worked example.",
"Prepare an explanatory comparison of approaches related to {x}, using a table and a short recommendation for a typical case.",
"Create a concise learning guide about {x}: include prerequisites, main concepts, and a short exercise.",
"Using an illustrative scenario, explain how {x} works and identify two common failure points.",
"Write an FAQ about {x} covering the basics, practical applications, and common mistakes.",
"Make a structured overview of {x} for someone who knows the basics but wants to apply the idea.",
"Describe three ways of approaching {x}, with concrete examples and a clear summary of their tradeoffs.",
],
"hard": [
"Resolve conflicting evidence about {x}.",
"Design and validate a rigorous evaluation of {x}.",
"Model uncertainty and competing objectives in decisions about {x}.",
"Build an evidence-based framework for assessing {x}: specify competing hypotheses, measurement choices, sensitivity checks, and decision rules.",
"Develop a research-grade investigation of {x}, including threats to validity, alternative explanations, and a reproducible evaluation strategy.",
"Analyze {x} as a system with interacting constraints; construct scenarios, identify feedback effects, and compare feasible decisions.",
"Specify a robust multi-stage approach to {x} that works under incomplete information, changing conditions, and contradictory requirements.",
"Evaluate alternative approaches involving {x} against explicit success criteria, account for uncertainty and unintended consequences, and justify a validation plan.",
]}

# Surface forms do not alter the underlying request or label. Same variants are
# used for every label. Each canonical topic/intent stays in only one split.
def wrappers(t):
    lower = t[0].lower() + t[1:]
    return [
        t,
        "Please help me with this: " + t,
        "I need your help. " + t,
        "Can you answer this? " + t,
        "For my current project: " + t,
        "Here's what I'm trying to do: " + lower,
        "I'm working on something and could use a clear response. " + t,
        "Task: " + t,
        "hey, " + lower,
        "I have a question. " + t,
        "Could you help with the following?\n" + t,
        "I want a useful answer to this request, without adding unrelated information. " + t,
        "For my notes, " + lower,
        "Quick request: " + t,
        t + " Thanks!",
        t + " Keep the answer relevant to the question.",
        "I haven't prepared anything yet. " + t,
        "Need help with this one: " + lower,
    ]

def norm(s):
    return re.sub(r"\s+", " ", s.strip().casefold())

def stable_hash(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

# Balance globally by label; rotate the one-record imbalance across splits.
TARGETS = {
    "train": {"easy": 26667, "medium": 26667, "hard": 26666},
    "validation": {"easy": 3333, "medium": 3333, "hard": 3334},
    "test": {"easy": 3334, "medium": 3333, "hard": 3333},
}

# Isolate subject groups across splits including subjects repeated in different
# domains. Maintain near 80:10:10 topic counts inside each domain.
def assign_topics():
    rng=random.Random(SEED)
    by_topic={}
    for d, config in DOMAINS.items():
        ts=config["topics"][:]
        assert len(ts) == len(set(ts)) == 30, (d,len(ts))
        rng.shuffle(ts)
        fixed=Counter(by_topic[norm(t)] for t in ts if norm(t) in by_topic)
        pending=[t for t in ts if norm(t) not in by_topic]
        remaining=[]
        for split, size in (("train",24),("validation",3),("test",3)):
            remaining += [split]*max(0,size-fixed[split])
        rng.shuffle(remaining)
        for t, split in zip(pending,remaining):
            by_topic[norm(t)] = split
        assert all(norm(t) in by_topic for t in ts)
    return by_topic

def make_rows():
    rng=random.Random(SEED)
    topic_splits=assign_topics()
    pools=defaultdict(list)
    for domain_name, config in DOMAINS.items():
        for topic in config["topics"]:
            split=topic_splits[norm(topic)]
            for label in LABELS:
                for i, template in enumerate(config[label]+COMMON[label]):
                    base=template.format(x=topic).strip()
                    core_id=stable_hash(norm(domain_name+"|"+topic+"|"+base))
                    vs=wrappers(base)
                    # Randomize variant order within each core for diversity.
                    # Always retain the natural unwrapped form as first variant
                    # unless dedup requires skipping it.
                    order=list(range(1,len(vs)))
                    rng.shuffle(order)
                    variants=[vs[0]]+[vs[j] for j in order]
                    pools[(split,label)].append((domain_name,topic,i,core_id,variants))
    all_rows=[]
    seen={}
    for split, target in TARGETS.items():
        for label, count in target.items():
            cores=pools[(split,label)]
            rng.shuffle(cores)
            rows=[]
            # Round robin across cores, balancing by topic/family instead of
            # producing many copies of a few requests.
            for round_no in range(len(wrappers("example"))):
                for d,topic,i,core_id,vs in cores:
                    if len(rows)>=count:
                        break
                    prompt=vs[round_no]
                    key=norm(prompt)
                    if key in seen:
                        continue
                    seen[key]=(split,label)
                    row={
                        "prompt":prompt,
                        "text":prompt,  # compatibility alias; train on ONE only
                        "label":label,
                        "label_id":LABEL_IDS[label],
                        "domain":d,
                        "topic":topic,
                        "group_id":stable_hash(norm(topic)),
                        "intent_id":core_id,
                        "split":split,
                    }
                    rows.append(row)
                if len(rows)>=count:
                    break
            if len(rows)!=count:
                raise ValueError(f"Insufficient unique rows for {split}/{label}: {len(rows)}")
            all_rows.extend(rows)
    rng.shuffle(all_rows)
    return all_rows

FIELDS = ["prompt","text","label","label_id","domain","topic","group_id","intent_id","split"]
def write_csv(path,rows,fields=FIELDS):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def audit(rows):
    assert len(rows)==100000
    assert len({norm(r["prompt"]) for r in rows}) == len(rows)
    assert all(r["text"]==r["prompt"] and LABEL_IDS[r["label"]]==r["label_id"] for r in rows)
    groups=defaultdict(set)
    intents=defaultdict(set)
    for r in rows:
        groups[r["group_id"]].add(r["split"])
        intents[r["intent_id"]].add(r["split"])
    assert all(len(v)==1 for v in groups.values())
    assert all(len(v)==1 for v in intents.values())
    counts=Counter((r["split"],r["label"]) for r in rows)
    assert counts==Counter({(s,l):n for s,x in TARGETS.items() for l,n in x.items()})
    words={l:sorted(len(r["prompt"].split()) for r in rows if r["label"]==l) for l in LABELS}
    def percentile(a,p): return a[round((len(a)-1)*p)]
    domains=defaultdict(Counter)
    for r in rows: domains[r["domain"]][r["label"]]+=1
    return {
        "rows":len(rows),"seed":SEED,"unique_normalized_prompts":len({norm(r["prompt"]) for r in rows}),
        "label_mapping":LABEL_IDS,"class_counts":dict(Counter(r["label"] for r in rows)),
        "split_class_counts":TARGETS,"domains":len(domains),
        "domain_class_counts":{d:dict(sorted(v.items())) for d,v in sorted(domains.items())},
        "distinct_topic_groups":len(groups),"distinct_intent_groups":len(intents),
        "topic_groups_crossing_splits":sum(len(v)>1 for v in groups.values()),
        "intent_groups_crossing_splits":sum(len(v)>1 for v in intents.values()),
        "prompt_word_lengths":{l:{"min":a[0],"p10":percentile(a,.1),"median":percentile(a,.5),"p90":percentile(a,.9),"max":a[-1]} for l,a in words.items()},
        "data_origin":"Synthetic, rule-based with manually authored topic and task families; not independently human-annotated.",
    }

def main():
    rows=make_rows()
    stats=audit(rows)
    for split in TARGETS:
        write_csv(ROOT/f"{split}.csv",[r for r in rows if r["split"]==split])
    write_csv(ROOT/"dataset.csv",rows)
    (ROOT/"dataset_stats.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    (ROOT/"label_map.json").write_text(json.dumps({"label2id":LABEL_IDS,"id2label":{str(v):k for k,v in LABEL_IDS.items()}},indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in stats.items() if k!="domain_class_counts"},indent=2))

if __name__=="__main__":
    main()
