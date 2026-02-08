#!/usr/bin/env python3
"""
Real-time GPU monitoring script for training.
Shows GPU utilization, memory usage, and provides recommendations.

Usage:
    python monitor_gpu.py
"""

import subprocess
import time
import sys
from datetime import datetime


def get_gpu_stats():
    """Get GPU utilization and memory stats using nvidia-smi."""
    try:
        result = subprocess.run(
            [
                'nvidia-smi',
                '--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu',
                '--format=csv,noheader,nounits'
            ],
            capture_output=True,
            text=True,
            check=True
        )

        stats = []
        for line in result.stdout.strip().split('\n'):
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 5:
                gpu_id, util, mem_used, mem_total, temp = parts
                stats.append({
                    'id': int(gpu_id),
                    'util': float(util),
                    'mem_used': float(mem_used),
                    'mem_total': float(mem_total),
                    'mem_pct': (float(mem_used) / float(mem_total)) * 100,
                    'temp': float(temp)
                })
        return stats
    except Exception as e:
        print(f"Error getting GPU stats: {e}")
        return []


def format_memory(mb):
    """Format memory in MB to GB."""
    return f"{mb / 1024:.2f}GB"


def print_stats(stats):
    """Print GPU stats in a formatted table."""
    print("\n" + "="*80)
    print(f"GPU Monitoring - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    print(f"{'GPU':<5} {'Util%':<10} {'Memory Used':<20} {'Memory %':<12} {'Temp':<8}")
    print("-"*80)

    total_util = 0
    total_mem_pct = 0

    for stat in stats:
        mem_str = f"{format_memory(stat['mem_used'])} / {format_memory(stat['mem_total'])}"
        print(
            f"{stat['id']:<5} "
            f"{stat['util']:>6.1f}%   "
            f"{mem_str:<20} "
            f"{stat['mem_pct']:>8.1f}%    "
            f"{stat['temp']:>4.0f}°C"
        )
        total_util += stat['util']
        total_mem_pct += stat['mem_pct']

    if stats:
        avg_util = total_util / len(stats)
        avg_mem = total_mem_pct / len(stats)

        print("-"*80)
        print(f"Average: Util={avg_util:.1f}%, Memory={avg_mem:.1f}%")

        # Recommendations
        print("\n📊 Recommendations:")
        if avg_util < 70:
            print("  ⚠️  GPU utilization LOW (<70%) - Consider:")
            print("     • Increase batch_size")
            print("     • Reduce num_workers (might be CPU-bound)")
            print("     • Check if data loading is bottleneck")
        elif avg_util > 95:
            print("  ✅ GPU utilization EXCELLENT (>95%)")
        else:
            print("  ✅ GPU utilization GOOD (70-95%)")

        if avg_mem < 50:
            print("  ⚠️  GPU memory underutilized (<50%) - Consider:")
            print("     • Increase batch_size significantly")
            print("     • Increase max_frames")
        elif avg_mem > 90:
            print("  ⚠️  GPU memory HIGH (>90%) - Risk of OOM!")
            print("     • Reduce batch_size")
            print("     • Reduce max_frames")
        elif avg_mem > 75:
            print("  ✅ GPU memory well utilized (75-90%)")
        else:
            print("  ✅ GPU memory healthy (50-75%)")

    print("="*80)


def monitor_loop(interval=5):
    """Monitor GPU stats in a loop."""
    print("Starting GPU monitoring (Press Ctrl+C to stop)...")
    print(f"Update interval: {interval} seconds")

    try:
        while True:
            stats = get_gpu_stats()
            if stats:
                # Clear screen (optional)
                print("\033[2J\033[H", end="")
                print_stats(stats)
            else:
                print("No GPU stats available")

            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        sys.exit(0)


if __name__ == "__main__":
    monitor_loop(interval=5)
