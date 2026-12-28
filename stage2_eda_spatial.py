"""
Stage 2: EDA & Spatial Telemetry Analysis for Togetherland
----------------------------------------------------------
What you learn here:
  1. Loading raw JSON event logs into pandas
  2. Cleaning IEEE 754 floating-point artifacts (e.g., 221.60000000000003 -> 221.6)
  3. Trajectory feature engineering: dt, distance (studs), speed (studs/s)
  4. Domain-based anomaly detection: flagging teleports vs. normal walking/sprinting
  5. Computing dwell time per spot and plotting a 2-panel EDA figure
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).parent / "data" / "sample_events.json"
OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# 1. Load raw JSON
df = pd.read_json(DATA_PATH)
print(f"Total raw rows: {len(df)}")
print("Event counts:\n", df["event_type"].value_counts(), "\n")

# 2. Clean floating-point noise & isolate spatial samples
pos = df[df["event_type"] == "pos_sample"].copy()
for col in ["ts", "server_ts", "x", "y", "z"]:
    pos[col] = pos[col].round(1)

pos = pos.sort_values(["session_id", "ts"]).reset_index(drop=True)

# 3. Feature engineering: movement kinematics per session
pos["dt"] = pos.groupby("session_id")["ts"].diff()
pos["dx"] = pos.groupby("session_id")["x"].diff()
pos["dy"] = pos.groupby("session_id")["y"].diff()
pos["dz"] = pos.groupby("session_id")["z"].diff()

pos["dist_studs"] = np.sqrt(pos["dx"]**2 + pos["dy"]**2 + pos["dz"]**2).fillna(0.0).round(2)
pos["speed_sps"] = np.where(pos["dt"] > 0, pos["dist_studs"] / pos["dt"], 0.0).round(2)

# Roblox default WalkSpeed is 16 studs/s; sprint is usually ~24-32 studs/s.
# Anything > 45 studs/s is likely a teleport, cutscene jump, vehicle, or speed exploit.
TELEPORT_THRESHOLD_SPS = 45.0
pos["is_teleport"] = pos["speed_sps"] > TELEPORT_THRESHOLD_SPS

print("Engineered trajectory table:")
print(pos[["ts", "realm", "x", "y", "z", "dt", "dist_studs", "speed_sps", "is_teleport"]].to_string(index=False))

# 4. Dwell-time summary per (realm, x, z) spot
# Each sample approximates ~dt seconds (default 2.0s for the first sample)
pos["dwell_sec"] = pos["dt"].fillna(2.0)
spots = (
    pos.groupby(["realm", "x", "z"], as_index=False)
    .agg(
        samples=("ts", "count"),
        dwell_sec=("dwell_sec", "sum"),
        avg_y=("y", "mean"),
    )
    .sort_values("dwell_sec", ascending=False)
)
print("\nTop dwell-time spots:")
print(spots.to_string(index=False))

# 5. Visualization: 2-panel Spatial + Kinematics plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Togetherland — Stage 2 Spatial EDA (Sample Session)", fontsize=13, fontweight="bold")

# Left panel: X-Z top-down map with dwell-time bubbles
for i in range(1, len(pos)):
    prev, curr = pos.iloc[i - 1], pos.iloc[i]
    style = "--" if curr["is_teleport"] else "-"
    color = "#ef4444" if curr["is_teleport"] else "#3b82f6"
    label = "Teleport / jump (>45 sps)" if (curr["is_teleport"] and i == pos[pos["is_teleport"]].index[0]) else None
    ax1.plot([prev["x"], curr["x"]], [prev["z"], curr["z"]], linestyle=style, color=color, linewidth=2, label=label)

sc = ax1.scatter(
    spots["x"],
    spots["z"],
    s=spots["dwell_sec"] * 45,
    c=spots["dwell_sec"],
    cmap="viridis",
    edgecolors="black",
    zorder=5,
)
for _, row in spots.iterrows():
    ax1.annotate(
        f"({row['x']:.0f}, {row['z']:.0f})\n{row['dwell_sec']:.1f}s",
        (row["x"], row["z"]),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=9,
    )

ax1.set_title("Top-Down Map (X vs Z) — Sized by Dwell Time")
ax1.set_xlabel("X (studs)")
ax1.set_ylabel("Z (studs)")
ax1.grid(True, alpha=0.3)
if pos["is_teleport"].any():
    ax1.legend(loc="best")
plt.colorbar(sc, ax=ax1, label="Dwell time (s)")

# Right panel: Speed over time (anomaly detection intuition)
ax2.plot(pos["ts"], pos["speed_sps"], marker="o", color="#2563eb", linewidth=2, label="Observed speed")
ax2.axhline(TELEPORT_THRESHOLD_SPS, color="#ef4444", linestyle="--", label=f"Threshold ({TELEPORT_THRESHOLD_SPS:.0f} sps)")
teleports = pos[pos["is_teleport"]]
if not teleports.empty:
    ax2.scatter(teleports["ts"], teleports["speed_sps"], color="#ef4444", s=90, zorder=5, label="Flagged jump")

ax2.set_title("Player Speed Over Time (Anomaly Spike)")
ax2.set_xlabel("Session time (s)")
ax2.set_ylabel("Speed (studs / sec)")
ax2.grid(True, alpha=0.3)
ax2.legend(loc="best")

plt.tight_layout()
out_path = OUT_DIR / "stage2_spatial_eda.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to: {out_path}")
