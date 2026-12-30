from urllib.request import urlopen
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import Tyre_graphs as T
from Tyre_graphs import apply_weights
from Tyre_graphs import polynomial_features



total_race_laps = T.total_race_laps
max_age = T.max_age
weights = T.weights

def predict_lap_time(compound, tyre_age, lap_number):
    """Predict lap time given tyre age, reversing the fuel adjustment for that lap."""
    w_comp = weights[compound]
    feat = polynomial_features(np.array([tyre_age]))
    fuel_adj_time = float(apply_weights(feat, w_comp)[0])
    # The car burns ~0.03s of fuel weight per lap
    real_time = fuel_adj_time - (0.03 * (lap_number - 1))
    return real_time

pit_loss = 22.0  # seconds lost during a pit stop

strategies_to_test = [
    ('MEDIUM', 'HARD'),
    ('HARD', 'MEDIUM'),
    ('SOFT', 'HARD'),
    ('SOFT', 'MEDIUM')
]

best_strategy = None
best_time = float('inf')
results = []

print(f"\n--- Testing 1-Stop Strategies (Total Laps: {total_race_laps}) ---")

for start_comp, next_comp in strategies_to_test:
    if start_comp not in weights or next_comp not in weights:
        continue  # skip if we don't have enough data to fit this compound

    # Test pitting on any lap between lap 10 and (total_laps - 10)
    for pit_lap in range(10, total_race_laps - 10):
        
        if pit_lap > max_age[start_comp] or ((total_race_laps-pit_lap) > max_age[next_comp]):
            continue

        total_time = 0.0

        # Stint 1
        for lap in range(1, pit_lap + 1):
            tyre_age = lap
            total_time += predict_lap_time(start_comp, tyre_age, lap)

        # Pit stop
        total_time += pit_loss

        # Stint 2
        for lap in range(pit_lap + 1, total_race_laps + 1):
            tyre_age = lap - pit_lap
            total_time += predict_lap_time(next_comp, tyre_age, lap)

        results.append({
            'strategy': f"{start_comp} -> {next_comp}",
            'pit_lap': pit_lap,
            'total_time': total_time
        })

        if total_time < best_time:
            best_time = total_time
            best_strategy = (start_comp, next_comp, pit_lap)

# Print top results
results_df = pd.DataFrame(results).sort_values('total_time').reset_index(drop=True)

print("\nTop 5 Strategies:")
for i in range(min(5, len(results_df))):
    row = results_df.iloc[i]
    mins = int(row['total_time'] // 60)
    secs = row['total_time'] % 60
    print(f"{i+1}. {row['strategy']} (Pit Lap {row['pit_lap']}) -> Total Time: {mins}m {secs:.2f}s")

mins = int(best_time // 60)
secs = best_time % 60
print(f"\nBest Strategy: Start on {best_strategy[0]}, Pit on Lap {best_strategy[2]} for {best_strategy[1]} ({mins}m {secs:.2f}s)")

plt.show()