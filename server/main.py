import asyncio
import json
import time
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, '/mnt/windows/AIMODEL/ids')

from ids.experiments.streaming import StreamConfig, StreamRunner

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DDoS IDS SOC API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connection manager for WebSocket clients
class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        if not self.active_connections:
            return
        message_str = json.dumps(message)
        for conn in self.active_connections[:]:
            try:
                await conn.send_text(message_str)
            except Exception as e:
                logger.warning(f"Failed to send to client: {e}")
                if conn in self.active_connections:
                    self.active_connections.remove(conn)

manager = ConnectionManager()

# IDS Stream Manager
class IDSManager:
    def __init__(self):
        self.config = None
        self.runner = None
        self.is_running = False
        self.demo_task = None

    def reset_runner(self):
        """Create a fresh runner for a new stream."""
        self.config = StreamConfig(
            data_dir='/mnt/windows/AIMODEL/ids/data', 
            mode='proposed',
            max_rows=50000,
            batch_size=250,
            warmup_batches=4,
            kswin_window=8,  # Smaller window for faster detection on small stream
            kswin_stat=4,
            kswin_alpha=0.01,  # More sensitive
        )
        self.runner = StreamRunner(self.config)
        logger.info(f"New runner created: {self.runner.n_batches} batches available")

    async def run_stream(self):
        """Background task that runs the stream and broadcasts to all connected clients."""
        if self.runner is None:
            self.reset_runner()
            
        self.is_running = True
        logger.info(f"Starting stream with {self.runner.n_batches} batches")
        
        while self.is_running and not self.runner.done:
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
                        "drift_features": report.drift_features,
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
                await manager.broadcast(payload)
                
                # Log progress
                status = "ADAPTED" if report.adapted else ("DRIFT" if report.drift_detected else "OK")
                logger.info(f"[Batch {report.batch:3d}] Acc: {report.accuracy:.3f} | F1: {report.f1:.3f} | "
                          f"Throughput: {report.throughput:,.0f}/s | {status} | Drift: {report.drift_detected} | Dist: {report.profile_distance:.4f}")
                
                await asyncio.sleep(0.8)  # Demo speed
                
            except StopIteration:
                logger.info("Stream exhausted")
                break
            except Exception as e:
                logger.error(f"Stream error: {e}")
                await asyncio.sleep(0.8)
        
        # Final summary
        summary = self.runner.summary()
        logger.info("DEMO COMPLETE - SUMMARY")
        for k, v in summary.items():
            logger.info(f"  {k}: {v}")
        
        self.is_running = False
        await manager.broadcast({
            "metrics": {"accuracy": summary.get('mean_accuracy', 0)},
            "alert": "Demo completed",
            "severity": "low"
        })

ids_manager = IDSManager()


@app.get("/status")
async def get_status():
    return {"running": ids_manager.is_running, "done": ids_manager.runner.done if ids_manager.runner else True}


@app.post("/start")
async def start_stream():
    if not ids_manager.is_running:
        ids_manager.reset_runner()  # Fresh runner every start
        ids_manager.demo_task = asyncio.create_task(ids_manager.run_stream())
    return {"message": "Stream started"}


@app.post("/stop")
async def stop_stream():
    ids_manager.is_running = False
    if ids_manager.demo_task:
        ids_manager.demo_task.cancel()
    return {"message": "Stream stopped"}


@app.post("/reset")
async def reset_stream():
    ids_manager.is_running = False
    if ids_manager.demo_task:
        ids_manager.demo_task.cancel()
    ids_manager.reset_runner()
    return {"message": "Stream reset - ready to start"}


@app.websocket("/ws/alerts")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive, listen for any client messages
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)