"""Small independently authored challenge set, separate from template bank."""
import csv
from pathlib import Path

DATA = {
"easy": """what's 18% of 250?
Convert 2.5 kilograms to grams.
Synonym for reliable?
What does HTTP stand for?
Write a Python expression to get the length of a list named items.
Give me a short Hindi translation of Good morning.
My hotel has a report with dates, room numbers, room types, and booking statuses. I only want a one-word answer: what column tells me whether a booking is cancelled?
What is the capital of Japan?
One sentence on what an API does, nothing else.
Fix the spelling: accomodation.
Is 17 an even number?
How do I reverse a string in Python using slicing?
Name one greenhouse gas.
I am reviewing stats notes on many different distributions and may ask follow-ups later. For now, simply define the median.
Write a subject line for asking HR about interview status.
Convert 14:30 to 12-hour time.
What is the full form of BERT?
Give one example of a primary key.
How many minutes are there in 3 hours?
Please read this whole sentence carefully because I keep confusing the terminology: when an experiment rejects a true null hypothesis, what type of error is it called?
In Git, which command shows the working tree status?
What does CSV stand for?
Which Excel function adds numbers in a range?
Make this sentence polite: send me the document.
I am preparing a presentation on data engineering with several diagrams and a lot of detail. I only need the expansion of ETL on this slide.
Round 3.678 to two decimal places.
What is the default HTTP port?
What is a triangle with three equal sides called?
Give me just the command to print the current directory on Linux.
What is a model's inference latency? One line please.""",
"medium": """Compare precision and recall with a worked example involving 100 predictions.
Create a 7-day SQL interview practice plan for a fresher.
Write a Python function to remove duplicate strings while preserving order, and show two test cases.
My sales table has order_id, city, amount and order_date. Write a query for monthly revenue by city.
Explain why a high accuracy score can be misleading on an imbalanced dataset.
Draft a short follow-up message to HR after a technical interview and provide a polite alternative.
Create a simple REST API in pseudocode for a to-do list, with endpoints and response codes.
Explain how Git merge and rebase differ and when a beginner should use each.
Calculate the mean, median, and population standard deviation for 2, 4, 4, 6, 9, showing the steps.
Suggest a dashboard with five KPIs for a small hotel.
How do I identify and remove duplicate lead records in a spreadsheet without losing unique records?
Plan an affordable weekend itinerary for a hypothetical visitor in a city, without looking up live prices.
Explain the difference between a transformer encoder and decoder with an example.
Make a monthly study schedule around 4 subjects, two hours a day and weekly revision.
Write a small Python script that reads a CSV and displays counts of each unique category.
Explain train, validation, and test splits and give a practical split example.
Create a basic schema for customers and orders, then show a query joining the tables.
Write a basic product requirements document for adding password reset to an existing web app.
Describe the steps involved in creating a Docker container for a small FastAPI app.
Explain the intuition behind p-values and confidence intervals using one simple example.
Show how to compute a rolling 7-day average from daily values in pandas.
Give a short comparison of two broad income statement metrics: gross margin and operating margin.
Help me create a checklist for testing a hotel booking form.
Write a beginner explanation of embeddings and cosine similarity, including an example.
Explain how to choose between a bar chart and a line chart using two mini scenarios.
Make three test cases for a registration form and explain what each checks.
Outline a basic workflow to OCR scanned invoices and organize the extracted fields.
There are four people available 2–5pm, 3–6pm, 1–4pm, and 3:30–7pm. Find the common meeting time and explain your method.
Design a basic spreadsheet to track internship applications and follow-up dates.
Walk me through creating a confusion matrix from actual and predicted class labels.""",
"hard": """Design Cortex's confidence-aware model router with calibrated quality forecasts, cost and latency objectives, fallback policy, and offline evaluation.
Prove correctness of Dijkstra's algorithm.
Debug a distributed consumer that commits offsets before durable writes; design idempotent recovery while preserving throughput and ordering guarantees.
Design a multitenant RAG service with isolation, authorization-aware retrieval, evaluation, monitoring and rollback.
Derive a Bayesian hierarchical model for hotel demand across different seasons and properties with sparse data.
Build a decision engine that routes requests across multiple inference providers under capacity, accuracy, latency and budget constraints; define optimization and fallback.
An A/B test improved CTR but revenue declined, and assignment was nonrandom because of a rollout bug. Design a defensible causal analysis and recovery experiment.
Optimize this scheduling problem: 12 jobs with precedence dependencies, heterogeneous GPU capacities, deadlines, uncertainty in run time, and varying inference cost.
Diagnose training-serving skew.
Design a dashboard data pipeline that reconciles event streams and financial records with late events, duplicate transactions, changes to definitions, and audit trails.
Prove a nontrivial convergence bound for gradient descent under smooth convex assumptions.
Plan a zero-downtime database migration with concurrent writes, schema changes, consistency checks, and safe rollback.
A classifier is well calibrated overall but underestimates risk in one small cohort. Design a validation and calibration strategy with uncertainty and fairness considerations.
Design a fault-tolerant booking engine that prevents overselling across concurrent OTA and direct bookings, accounting for stale inventory and retries.
Derive the EM algorithm for a Gaussian mixture model with missing observations and discuss identifiability.
Create an experiment evaluating whether contextual retrieval improves factual accuracy independently of model size, using controls, annotation methods, and statistical analysis.
Resolve a distributed deadlock without violating consistency.
Build a multi-objective optimization method for selecting model placement across local CPUs, GPUs and cloud APIs under workload and hardware uncertainty.
Design a privacy-preserving federated learning evaluation with non-IID clients, communication budgets, attack-resilient aggregation, and ablation studies.
Investigate mismatches between OTA data and internal hotel revenue across time zones, cancellations, delayed settlements, and tax adjustments; propose automated reconciliation.
Design an evidence-based migration plan for a legacy monolith with unstable interfaces, limited downtime, and contractual SLA obligations.
Estimate causal effects with unmeasured confounding.
A forecasting model meets offline error targets but consistently understaffs weekends after deployment. Develop diagnostics and a revised evaluation metric and decision policy.
Develop an algorithm for selecting retraining triggers under concept drift, noisy monitoring signals, limited labeling budgets, and asymmetric business costs.
Prove or refute the claim that optimizing accuracy alone always minimizes expected misclassification cost.
Design a controlled benchmarking methodology comparing BERT routing classifiers with different sizes while isolating hardware, batch size, data leakage, and latency variability.
Build a multi-region deployment architecture with constrained operating spend, explicit recovery targets, and a quantitative reliability tradeoff.
A large data join generates plausible totals but several customer cohorts disappear. Explain how to identify overlapping keys, temporal join issues, aggregation grain changes, and missingness bias.
Derive and validate a constrained integer programming model for assigning shifts fairly while satisfying skills, availability, staffing and maximum-hours requirements.
Evaluate whether semantic caching can safely replace repeated LLM inference when prompts have near-identical embeddings but different factual constraints; propose a rigorous test and fallback policy."""
}
rows=[]
for label, block in DATA.items():
    prompts=block.splitlines()
    assert len(prompts)==30,(label,len(prompts))
    for prompt in prompts:
        rows.append({"prompt":prompt,"text":prompt,"label":label,"label_id":{"easy":0,"medium":1,"hard":2}[label]})
assert len({r["prompt"].casefold() for r in rows})==90
import random
random.Random(20261228).shuffle(rows)
with (Path(__file__).resolve().parent/"challenge.csv").open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["prompt","text","label","label_id"])
    w.writeheader();w.writerows(rows)
