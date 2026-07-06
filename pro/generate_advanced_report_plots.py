import json
import matplotlib.pyplot as plt
import numpy as np
import os
from math import pi

# Load data
data_path = "/Users/samikshagurung/Desktop/pro/rag_evaluation_results.json"
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

per_question = data.get("per_question", [])

# Advanced Plot 1: Radar Chart (Overall Performance footprint)
# Summarise metrics
total = len(per_question)
if total > 0:
    hit_rate = sum(1 for q in per_question if q.get("hit")) / total
    faithfulness = sum(1 for q in per_question if q.get("faithful")) / total
    avg_conf = sum(q.get("confidence", 0) for q in per_question) / total / 100.0  # normalize
    # Latency normalised (assuming peak latency shouldn't exceed 60s, so 60000ms. 0 latency = 1.0 score)
    avg_latency = sum(q.get("latency_ms", 60000) for q in per_question) / total
    efficiency = max(0, 1.0 - (avg_latency / 60000.0))
    hallucination_resilience = 1.0 - (sum(1 for q in per_question if q.get("hallucinated")) / total)
else:
    hit_rate = faithfulness = avg_conf = efficiency = hallucination_resilience = 0

labels=np.array(['Retrieval Hit Rate', 'Faithfulness', 'Answer Confidence', 'System Efficiency', 'No Hallucination'])
stats=np.array([hit_rate, faithfulness, avg_conf, efficiency, hallucination_resilience])

angles=np.linspace(0, 2*np.pi, len(labels), endpoint=False)
stats=np.concatenate((stats,[stats[0]]))
angles=np.concatenate((angles,[angles[0]]))

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, stats, color='#1e3a8a', linewidth=2, linestyle='solid')
ax.fill(angles, stats, color='#1e3a8a', alpha=0.25)
ax.set_theta_offset(pi / 2)
ax.set_theta_direction(-1)
ax.set_thetagrids(angles[:-1] * 180/np.pi, labels, fontsize=12, weight='bold')
ax.set_ylim(0, 1)
plt.title("RAG System Performance Radar Score\n", size=16, weight="bold", color="#1e3a8a")
os.makedirs("/Users/samikshagurung/Desktop/pro/plots", exist_ok=True)
plt.savefig("/Users/samikshagurung/Desktop/pro/plots/advanced_radar_chart.png", dpi=300, bbox_inches="tight")
plt.close()

# Advanced Plot 2: Success Quadrant 
# Latency vs Confidence with Hit/Faithful color coding
colors = []
for q in per_question:
    hit = q.get("hit")
    faithful = q.get("faithful")
    if hit and faithful: colors.append("#22c55e")  # Green = Perfect
    elif hit and not faithful: colors.append("#eab308") # Yellow = Retrieved well, generated bad
    elif not hit and faithful: colors.append("#3b82f6") # Blue = Retrieved bad, generated gracefully
    else: colors.append("#ef4444") # Red = Complete fail

x = [q.get("latency_ms", 0)/1000 for q in per_question]
y = [q.get("confidence", 0) for q in per_question]

plt.figure(figsize=(10, 7))
plt.scatter(x, y, color=colors, s=150, alpha=0.7, edgecolors="white", linewidth=1.5)

# Add quadrant lines (Medians)
median_latency = np.median(x) if x else 30
median_conf = np.median(y) if y else 50
plt.axvline(median_latency, color='gray', linestyle='--', alpha=0.5)
plt.axhline(median_conf, color='gray', linestyle='--', alpha=0.5)

# Legends
import matplotlib.patches as mpatches
green_patch = mpatches.Patch(color='#22c55e', label='Perfect (Hit & Faithful)')
yellow_patch = mpatches.Patch(color='#eab308', label='Retrieve OK, Gen Failed')
blue_patch = mpatches.Patch(color='#3b82f6', label='Retrieve Fail, Gen OK')
red_patch = mpatches.Patch(color='#ef4444', label='Complete Failure')
plt.legend(handles=[green_patch, yellow_patch, blue_patch, red_patch], loc="lower left", fontsize=10)

plt.title("RAG Success Quadrant: Confidence vs Latency", fontsize=15, weight="bold")
plt.xlabel("Latency (Seconds)", fontsize=12)
plt.ylabel("Model Confidence (%)", fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.savefig("/Users/samikshagurung/Desktop/pro/plots/advanced_success_quadrant.png", dpi=300, bbox_inches="tight")
plt.close()

print("Plots successfully generated in Desktop/pro/plots/")
