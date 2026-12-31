import React, { useState, useEffect } from 'react';

export const MetricsCards = () => {
  const [metrics, setMetrics] = useState({ accuracy: 0, throughput: 0 });
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws');
    ws.onmessage = (event) => setMetrics(JSON.parse(event.data));
    return () => ws.close();
  }, []);

  return (
    <div className="grid grid-cols-1 gap-4">
      <div className="p-4 bg-slate-900 rounded-lg">
        <p className="text-sm text-gray-400">Accuracy</p>
        <p className="text-2xl font-bold">{(metrics.accuracy * 100).toFixed(2)}%</p>
      </div>
      <div className="p-4 bg-slate-900 rounded-lg">
        <p className="text-sm text-gray-400">Throughput</p>
        <p className="text-2xl font-bold">{metrics.throughput} flows/s</p>
      </div>
    </div>
  );
};
