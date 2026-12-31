#!/usr/bin/env python3
"""
Demo script that runs the StreamRunner and pushes live data to the dashboard WebSocket.
"""
import asyncio
import json
import time
import threading
from datetime import datetime

# Add project to path
import sys
sys.path.insert(0, '/mnt/windows/AIMODEL/ids')

from ids.experiments.streaming import StreamRunner, StreamConfig

# Import FastAPI app's connection manager
import sys
sys.path.insert(0, '/mnt/windows/AIMODEL/ids/server')
from main import manager


class DashboardDemo:
    """Runs StreamRunner and broadcasts updates to connected WebSocket clients."""
    
    def __init__(self, config=None):
        self.config = config or StreamConfig(
            max_rows=50000,
            batch_size=250,
            warmup_batches=4,
            kswin_window=12,
            kswin_stat=4,
            mode='proposed',
            threshold=0.50
        )
        self.runner = StreamRunner(self.config)
        self.running = False
        
    async def broadcast_loop(self, interval=1.0):
        """Main loop: step the runner and broadcast to WebSocket clients."""
        self.running = True
        print(f"[Demo] Starting with {self.runner.n_batches} batches")
        
        while self.running and not self.runner.done:
            try:
                report = self.runner.step()
                
                # Prepare payload for dashboard
                payload = {
                    "metrics": {
                        "accuracy": report.accuracy,
                        "f1": report.f1,
                        "throughput": report.throughput,
                        "precision": report.precision,
                        "recall": report.recall,
                        "attack_rate": report.attack_rate,
                        "mean_ddos_score": report.mean_ddos_score,
                        "drift_detected": report.drift_detected,
                        "profile_distance": report.profile_distance,
                        "confirmed": report.confirmed,
                        "adapted": report.adapted,
                        "fpr": report.fpr,
                        "batch": report.batch,
                        "seen": report.seen,
                    },
                    "alert": None
                }
                
                # Generate alert if drift detected
                if report.drift_detected:
                    severity = "high" if report.confirmed else "medium"
                    msg = f"Drift Detected - Distance: {report.profile_distance:.4f}"
                    if report.confirmed:
                        msg += " | MODEL ADAPTED"
                    payload["alert"] = msg
                    payload["severity"] = severity
                
                # Broadcast to all connected WebSocket clients
                if manager.active_connections:
                    message = json.dumps(payload)
                    for conn in manager.active_connections[:]:
                        try:
                            await conn.send_text(message)
                        except:
                            manager.active_connections.remove(conn)
                
                # Log progress
                status = "🟢 ADAPTED" if report.adapted else ("🟡 DRIFT" if report.drift_detected else "⚪")
                print(f"[Batch {report.batch:3d}] Acc: {report.accuracy:.3f} | F1: {report.f1:.3f} | "
                      f"Throughput: {report.throughput:,.0f}/s | {status}")
                
                await asyncio.sleep(interval)
                
            except StopIteration:
                print("[Demo] Stream exhausted")
                break
            except Exception as e:
                print(f"[Demo] Error: {e}")
                await asyncio.sleep(interval)
        
        # Final summary
        summary = self.runner.summary()
        print("\n" + "="*60)
        print("DEMO COMPLETE - SUMMARY")
        print("="*60)
        for k, v in summary.items():
            print(f"  {k}: {v}")
        
        # Broadcast completion
        if manager.active_connections:
            final_msg = json.dumps({
                "metrics": {"accuracy": summary.get('mean_accuracy', 0)},
                "alert": "Demo completed",
                "severity": "low"
            })
            for conn in manager.active_connections[:]:
                try:
                    await conn.send_text(final_msg)
                except:
                    pass
    
    def stop(self):
        self.running = False


async def main():
    demo = DashboardDemo()
    await demo.broadcast_loop(interval=0.8)  # 800ms per batch for demo speed


if __name__ == "__main__":
    asyncio.run(main())