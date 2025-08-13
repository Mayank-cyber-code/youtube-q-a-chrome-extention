import os
import requests
import time
import csv
import pandas as pd
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from google.cloud import monitoring_v3
from google.protobuf.timestamp_pb2 import Timestamp

# API and Cloud parameters - update with your values
API_URL = "https://youtube-chatbot-307433217822.asia-south1.run.app/api/ask"
SESSION_ID = "eval_session"

# Auth cookie with the signed session token
AUTH_COOKIE = {"session_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.NDE0MjA2MjE4NQ.NGkuXXsuZ6YoTx0zHn5oxB13dK7_dZZxQbwC3miQI_8"}

# Environment variable to detect if auth is disabled on backend
DISABLE_AUTH = os.getenv("DISABLE_AUTH", "False").lower() == "true"

project_id = "youtube-chatbot-468608"
service_name = "youtube-chatbot"
region = "asia-south1"

# Initialize Monitoring Client and time interval (last 1 hour)
client = monitoring_v3.MetricServiceClient()
now = time.time()
start_timestamp = Timestamp()
start_timestamp.FromSeconds(int(now - 3600))
end_timestamp = Timestamp()
end_timestamp.FromSeconds(int(now))
interval = monitoring_v3.TimeInterval()
interval.start_time = start_timestamp
interval.end_time = end_timestamp

# Smoothing function for BLEU
smooth_fn = SmoothingFunction().method1

def fetch_metric_sum(filter_str):
    total = 0
    for resp in client.list_time_series(
        request={
            "name": f"projects/{project_id}",
            "filter": filter_str,
            "interval": interval,
            "view": monitoring_v3.ListTimeSeriesRequest.TimeSeriesView.FULL,
        }
    ):
        for point in resp.points:
            if hasattr(point.value, "int64_value") and point.value.int64_value is not None:
                total += point.value.int64_value
    return total


def fetch_median_latency(filter_str):
    latencies = []
    for resp in client.list_time_series(
        request={
            "name": f"projects/{project_id}",
            "filter": filter_str,
            "interval": interval,
            "view": monitoring_v3.ListTimeSeriesRequest.TimeSeriesView.FULL,
        }
    ):
        for point in resp.points:
            dist = point.value.distribution_value
            if dist and dist.mean is not None:
                latencies.append(dist.mean)
    return sum(latencies) / len(latencies) if latencies else None


# Metric filters
request_filter = (
    f'metric.type="run.googleapis.com/request_count" AND '
    f'resource.labels.service_name="{service_name}" AND '
    f'resource.labels.location="{region}"'
)

error_filter = (
    f'{request_filter} AND ('
    'metric.labels.response_code="400" OR metric.labels.response_code="401" OR '
    'metric.labels.response_code="403" OR metric.labels.response_code="404" OR '
    'metric.labels.response_code="429" OR '
    'metric.labels.response_code="500" OR metric.labels.response_code="501" OR '
    'metric.labels.response_code="502" OR metric.labels.response_code="503" OR '
    'metric.labels.response_code="504" OR metric.labels.response_code="505" OR '
    'metric.labels.response_code="506" OR metric.labels.response_code="507" OR '
    'metric.labels.response_code="508" OR metric.labels.response_code="510" OR '
    'metric.labels.response_code="511" OR metric.labels.response_code="598" OR '
    'metric.labels.response_code="599")'
)

latency_filter = (
    f'metric.type="run.googleapis.com/request_latencies" AND '
    f'resource.labels.service_name="{service_name}" AND '
    f'resource.labels.location="{region}"'
)

# Fetch monitoring metrics
total_requests = fetch_metric_sum(request_filter)
total_errors = fetch_metric_sum(error_filter)
error_rate = (total_errors / total_requests * 100) if total_requests else 0
median_latency = fetch_median_latency(latency_filter)

print(f"Total Requests last hour: {total_requests}")
print(f"Total Errors last hour: {total_errors}")
print(f"Error Rate: {error_rate:.2f}%")
print(f"Median Latency (seconds): {median_latency}")

# Define test cases
test_cases = [
    {
        "video_url": "https://www.youtube.com/watch?v=81Y5IUgZPhE",
        "question": "What was discussed in Prime Minister Modi's call with Ukraine's President Zelensky?",
        "reference": "Prime Minister Modi reaffirmed India's commitment to a peaceful settlement of the Ukraine conflict and promised full support. Zelensky emphasized reducing Russian energy exports, especially oil, to limit funding for the war. The conversation also touched on the upcoming Trump-Putin summit and a possible Modi-Zelensky meeting at the UN General Assembly."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=dXgEy62nreY",
        "question": "What is the main topic covered in this video?",
        "reference": "This video covers the key developments and impacts related to the Russia-Ukraine conflict focusing on diplomatic efforts and international reactions."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=4XYzkd9b1Ws",
        "question": "Who are the main speakers or personalities featured in the video?",
        "reference": "The video features political leaders and analysts discussing global diplomatic relations and strategies related to international conflicts."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=5MuIMqhT8DM&t=47s",
        "question": "What are the main points summarized in the video starting at 47 seconds?",
        "reference": "The video discusses the critical importance of sleep for both brain and body health, explaining how sleep supports learning and memory by enabling the brain to consolidate new information. It also highlights the detrimental effects of sleep deprivation on cognitive function, immune defense, and overall wellness, including links to aging, cancer, and genetic health. Practical tips for improving sleep quality, such as maintaining regular sleep schedules and keeping a cool bedroom, are also provided."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=o_XVt5rdpFY",
        "question": "What is the focus of the video?",
        "reference": "The video focuses on revealing the secrets of how polyglots learn multiple languages effectively. It discusses different language learning methods used by successful polyglots, emphasizes the importance of enjoying the language learning process, and shares practical principles for achieving fluency through personalized and enjoyable study routines."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=RNZeqzXFatI",
        "question": "What key message does the video convey regarding international space exploration and travel to Mars?",
        "reference": "The video highlights NASA's efforts to develop advanced rocket technologies, specifically nuclear thermal rockets, that could drastically reduce travel time to Mars to about 100 days. It emphasizes the importance of these innovations for future human missions, addressing challenges such as resource consumption, radiation exposure, and the need for faster, more efficient propulsion systems to enable sustainable deep space exploration. The video also discusses how breakthroughs in rocket technology can advance international space collaboration and the future of interplanetary travel."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=nNeXzE629EY",
        "question": "Who provides insights or commentary in the video?",
        "reference": "The video features commentary by experts and political commentators on the international geopolitical situation."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=3xc0VFAyALU",
        "question": "What is the video mainly about?",
        "reference": "The video covers Pakistan Army Chief Asim Munir’s nuclear threats against India made from US soil, his warnings about missile strikes on Indian dams, and the broader geopolitical tensions between India and Pakistan, including India’s military responses such as Operation Sindoor."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=MbOj2CUg4yM",
        "question": "What are the highlights covered in the video?",
        "reference": "Highlights include key diplomatic conversations, peace initiatives, and the broader context of the Russia-Ukraine conflict."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=fcnAADxXohY",
        "question": "Who is the main narrator or speaker in the video?",
        "reference": "The video is narrated by a journalist providing in-depth analysis of current events in international diplomacy."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=iUn5F52SNuY",
        "question": "What topic does the video cover in detail?",
        "reference": "It covers discussions on global diplomatic efforts to resolve ongoing conflicts and the roles played by major countries."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=EZi_lRYtjFw",
        "question": "What is the central theme of the video?",
        "reference": "The central theme is an examination of recent diplomatic negotiations and their impact on international peace."
    },
    {
        "video_url": "https://www.youtube.com/watch?v=0TI6ceqKxpQ",
        "question": "What is the main content discussed in the video?",
        "reference": "The video details the 12-day conflict between Israel and Iran in June 2025, covering the surprise Israeli airstrikes targeting Iranian nuclear and military sites, the subsequent Iranian missile responses, and the ceasefire negotiation influenced by the US and Qatar. It discusses political and strategic elements including the roles of Trump and Netanyahu, the impact on Iran's nuclear program, and the broader geopolitical implications of the war in the Middle East."
    }
]

# Initialize evaluation objects
rouge = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
results = []

# Evaluation loop
for case in test_cases:
    try:
        start_time = time.time()

        # Skip sending cookie if auth disabled
        if DISABLE_AUTH:
            response = requests.post(
                API_URL,
                json={
                    "video_url": case["video_url"],
                    "question": case["question"],
                    "session_id": SESSION_ID,
                },
                timeout=30,
            )
        else:
            response = requests.post(
                API_URL,
                json={
                    "video_url": case["video_url"],
                    "question": case["question"],
                    "session_id": SESSION_ID,
                },
                cookies=AUTH_COOKIE,
                timeout=30,
            )

        latency = time.time() - start_time

        if response.status_code != 200:
            print(f"API error {response.status_code} for {case['video_url']}: {response.text}")
            continue

        data = response.json()
        answer = data.get("answer", "")
        similarity = data.get("similarity")
        api_lat = data.get("latency", latency)

        if not answer.strip():
            print(f"Warning: Empty answer for {case['video_url']}")

        bleuscore = sentence_bleu(
            [case["reference"].split()],
            answer.split(),
            smoothing_function=smooth_fn
        ) if answer else 0

        rouge_scores = rouge.score(case["reference"], answer) if answer else {"rouge1": 0, "rougeL": 0}

        results.append({
            "video_url": case["video_url"],
            "question": case["question"],
            "answer": answer,
            "reference": case["reference"],
            "api_latency_sec": round(api_lat, 2),
            "bleu": round(bleuscore, 3),
            "rouge1": round(rouge_scores["rouge1"].fmeasure, 3),
            "rougeL": round(rouge_scores["rougeL"].fmeasure, 3),
            "semantic_similarity": round(similarity, 3) if similarity is not None else "",
            "cloud_total_requests": total_requests,
            "cloud_total_errors": total_errors,
            "cloud_error_rate_percent": round(error_rate, 3),
            "cloud_median_latency_sec": round(median_latency if median_latency else 0, 3)
        })
    except Exception as e:
        print(f"Exception while processing {case['video_url']}: {e}")

# Save results
if results:
    outfile = "evaluation_results_with_cloud_similarity.csv"
    fields = results[0].keys()
    with open(outfile, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {outfile}")
else:
    print("No results to save.")

# Generate plots
if results:
    df = pd.DataFrame(results)

    plt.figure(figsize=(8, 6))
    plt.scatter(df.semantic_similarity, df.bleu, alpha=0.7)
    plt.xlabel("Semantic Similarity")
    plt.ylabel("BLEU Score")
    plt.title("BLEU vs Semantic Similarity")
    plt.grid()
    plt.savefig("bleu_vs_semantic_similarity.png")
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.scatter(df.semantic_similarity, df.rouge1, alpha=0.7, color="green")
    plt.xlabel("Semantic Similarity")
    plt.ylabel("ROUGE-1 Score")
    plt.title("ROUGE-1 vs Semantic Similarity")
    plt.grid()
    plt.savefig("rouge1_vs_semantic_similarity.png")
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(df.api_latency_sec, bins=10, color="purple", alpha=0.7)
    plt.xlabel("API Latency (seconds)")
    plt.ylabel("Frequency")
    plt.title("API Latency Histogram")
    plt.grid()
    plt.savefig("api_latency_histogram.png")
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(df.cloud_median_latency_sec, bins=10, color="orange", alpha=0.7)
    plt.xlabel("Cloud Median Latency (seconds)")
    plt.ylabel("Frequency")
    plt.title("Cloud Median Latency Histogram")
    plt.grid()
    plt.savefig("cloud_median_latency_histogram.png")
    plt.close()

    print("Generated plots: BLEU vs Sim, ROUGE-1 vs Sim, API Latency, Cloud Latency")
