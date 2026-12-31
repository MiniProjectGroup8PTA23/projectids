import React, { useEffect, useState } from 'react';

interface Alert {
  is_drift: boolean;
  batch: number;
  [key: string]: unknown;
}

export const ThreatFeed = () => {
  const [alerts, setAlerts] = useState<Alert[]>([]);

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/alerts');
    ws.onmessage = (event) => {
      const alert = JSON.parse(event.data);
      setAlerts(prev => [alert, ...prev].slice(0, 10));
    };
    return () => ws.close();
  }, []);

  return (
    <div className="bg-gray-900 p-4 rounded-lg border border-gray-700 h-full">
      <h2 className="text-xl font-bold text-red-500 mb-4">Live Threat Feed</h2>
      <div className="space-y-2">
        {alerts.map((a, i) => (
          <div key={i} className="p-2 bg-gray-800 rounded text-sm text-gray-300">
            {a.is_drift ? '🚨 DRIFT DETECTED' : '✅ Stable'} - Batch {a.batch}
          </div>
        ))}
      </div>
    </div>
  );
};
