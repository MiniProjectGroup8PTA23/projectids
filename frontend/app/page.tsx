"use client";
import React, { useEffect, useState, useRef } from "react";
import { 
  AlertTriangle, ShieldCheck, Activity, Zap, Server, 
  TrendingUp, TrendingDown, Target, Wifi, HardDrive, 
  Cpu, MemoryStick, Network, Shield, BarChart3,
  RefreshCw, Play, Pause, Settings, X, Maximize2
} from "lucide-react";
import { 
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, 
  Legend, ComposedChart, Cell
} from 'recharts';

export default function Dashboard() {
  const [metrics, setMetrics] = useState({
    accuracy: 0.99, 
    throughput: 12500,
    f1: 0.98,
    precision: 0.97,
    recall: 0.99,
    attack_rate: 0.15,
    drift_detected: false,
    profile_distance: 0.0,
    confirmed: false,
    adapted: false,
    fpr: 0.01,
    batch: 0,
    seen: 0,
  });
  const [history, setHistory] = useState<{ 
    time: string, 
    accuracy: number, 
    throughput: number,
    f1: number,
    precision: number,
    recall: number,
    drift_distance: number,
    adapted: boolean
  }[]>([]);
  const [alerts, setAlerts] = useState([
    { timestamp: "10:00:01", msg: "Drift Detected - Feature Importance Shift", severity: "medium", batch: 12 },
    { timestamp: "09:55:12", msg: "DDoS Attack Blocked - Source: 192.168.1.5", severity: "high", batch: 10 },
  ]);
  const [featureImportance, setFeatureImportance] = useState<Record<string, number>>({});
  const [driftFeatures, setDriftFeatures] = useState<string[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [chartMode, setChartMode] = useState<'throughput' | 'accuracy' | 'drift' | 'composed'>('composed');
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    const connect = () => {
      const ws = new WebSocket("ws://localhost:8000/ws/alerts");
      wsRef.current = ws;
      
      ws.onopen = () => { setWsConnected(true); setIsRunning(true); };
      ws.onclose = () => { setWsConnected(false); setIsRunning(false); setTimeout(connect, 3000); };
      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.metrics) {
            setMetrics(data.metrics);
            setHistory(prev => [...prev.slice(-50), {
                time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
                accuracy: data.metrics.accuracy * 100,
                throughput: data.metrics.throughput / 1000,
                f1: data.metrics.f1 * 100,
                precision: data.metrics.precision * 100,
                recall: data.metrics.recall * 100,
                drift_distance: data.metrics.profile_distance,
                adapted: data.metrics.adapted,
            }]);
            if (data.metrics.drift_features) {
              setDriftFeatures(data.metrics.drift_features);
            }
          }
          if (data.alert) {
            setAlerts(prev => [{ 
              timestamp: new Date().toLocaleTimeString(), 
              msg: data.alert, 
              severity: data.severity || "medium",
              batch: data.metrics?.batch || 0
            }, ...prev.slice(0, 99)]);
          }
        } catch (e) { console.error('WS parse error', e); }
      };
      ws.onerror = () => { ws.close(); };
    };
    connect();
    return () => { wsRef.current?.close(); };
  }, []);

  // Generate synthetic feature importance for demo
  useEffect(() => {
    const features = [
      'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
      'Fwd Packet Length Max', 'Bwd Packet Length Max', 'Flow Bytes/s',
      'Flow Packets/s', 'Flow IAT Mean', 'Fwd IAT Mean', 'Bwd IAT Mean',
      'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
      'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
      'Min Packet Length', 'Max Packet Length', 'Packet Length Mean',
      'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count',
      'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count'
    ];
    const interval = setInterval(() => {
      const newImportance: Record<string, number> = {};
      features.forEach(f => { newImportance[f] = Math.random(); });
      setFeatureImportance(newImportance);
    }, 1500);
    return () => clearInterval(interval);
  }, []);

  const topFeatures = Object.entries(featureImportance)
    .sort(([,a], [,b]) => b - a)
    .slice(0, 10);

  const chartColors = {
    throughput: '#f59e0b',
    accuracy: '#06b6d4',
    f1: '#22c55e',
    precision: '#a855f7',
    recall: '#ec4899',
    drift: '#ef4444'
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-6 font-sans">
      {/* Header */}
      <header className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-6 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-3">
            <div className="p-2 bg-slate-900/50 rounded-xl border border-slate-800">
              <Target className="text-cyan-400" size={24} />
            </div>
            <div>
              <h1 className="text-2xl md:text-3xl font-extrabold text-white">SOC Command Center</h1>
              <p className="text-slate-400 text-sm">Online DDoS Detection · Drift-Aware Adaptation · Real-time Stream</p>
            </div>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {/* Connection Status */}
          <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-medium ${
            wsConnected ? 'bg-green-950/30 text-green-400 border-green-900' : 'bg-red-950/30 text-red-400 border-red-900'
          }`}>
            <div className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`} />
            {wsConnected ? 'LIVE' : 'RECONNECTING...'}
          </div>
          {/* Stream Control */}
          <div className="flex items-center gap-2">
            <button 
              onClick={() => wsRef.current?.send(JSON.stringify({cmd: isRunning ? 'pause' : 'resume'}))}
              className="px-3 py-1.5 bg-slate-900/50 border border-slate-800 rounded-lg text-xs font-medium hover:border-slate-700 transition-colors flex items-center gap-1"
            >
              {isRunning ? <Pause size={14} /> : <Play size={14} />}
              <span>{isRunning ? 'PAUSE' : 'RESUME'}</span>
            </button>
            <button className="px-3 py-1.5 bg-slate-900/50 border border-slate-800 rounded-lg text-xs font-medium hover:border-slate-700 transition-colors flex items-center gap-1">
              <RefreshCw size={14} /> RESET
            </button>
          </div>
        </div>
      </header>

      {/* Main Grid */}
      <div className="grid grid-cols-12 gap-4 md:gap-6">
        {/* Metric Cards Row */}
        <div className="col-span-12 grid grid-cols-2 md:grid-cols-4 gap-4">
          <MetricCard 
            title="Detection Accuracy" 
            value={`${metrics.accuracy.toFixed(2)}%`}
            trend={metrics.accuracy > 0.98 ? '+0.12%' : '-0.05%'}
            trendUp={metrics.accuracy > 0.98}
            icon={<ShieldCheck className="text-cyan-400" />}
            sparkline={history.slice(-20).map(h => h.accuracy)}
            sparkColor="#06b6d4"
          />
          <MetricCard 
            title="F1 Score" 
            value={`${(metrics.f1 * 100).toFixed(2)}%`}
            trend="+0.08%"
            trendUp={true}
            icon={<BarChart3 className="text-emerald-400" />}
            sparkline={history.slice(-20).map(h => h.f1)}
            sparkColor="#22c55e"
          />
          <MetricCard 
            title="Throughput" 
            value={`${(metrics.throughput / 1000).toFixed(1)}k/s`}
            trend="~12k avg"
            trendUp={true}
            icon={<Zap className="text-amber-400" />}
            sparkline={history.slice(-20).map(h => h.throughput)}
            sparkColor="#f59e0b"
          />
          <MetricCard 
            title="Drift Distance" 
            value={(metrics.profile_distance ?? 0).toFixed(4)}
            trend={metrics.drift_detected ? 'ALERT!' : 'Stable'}
            trendUp={!metrics.drift_detected}
            icon={metrics.drift_detected ? <AlertTriangle className="text-red-400 animate-pulse" /> : <Activity className="text-violet-400" />}
            sparkline={history.slice(-20).map(h => (h.drift_distance ?? 0) * 100)}
            sparkColor="#ef4444"
            alert={metrics.drift_detected}
          />
        </div>

        {/* Main Charts Area */}
        <div className="col-span-12 lg:col-span-8 space-y-4">
          {/* Chart Mode Tabs */}
          <div className="flex gap-2 bg-slate-900/50 p-1 rounded-xl border border-slate-800" role="tablist">
            {[
              { id: 'composed', label: 'Overview', icon: <Activity size={14} /> },
              { id: 'throughput', label: 'Throughput', icon: <Zap size={14} /> },
              { id: 'accuracy', label: 'Accuracy', icon: <Target size={14} /> },
              { id: 'drift', label: 'Drift Monitor', icon: <TrendingUp size={14} /> },
            ].map(tab => (
              <button
                key={tab.id}
                onClick={() => setChartMode(tab.id as any)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                  chartMode === tab.id 
                    ? 'bg-slate-800 text-white shadow-md' 
                    : 'text-slate-400 hover:text-slate-200'
                }`}
                role="tab"
                aria-selected={chartMode === tab.id}
              >
                {tab.icon} {tab.label}
              </button>
            ))}
          </div>

          {/* Dynamic Chart Container */}
          <div className="bg-slate-900/50 rounded-2xl border border-slate-800 overflow-hidden">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <h2 className="text-lg font-bold flex items-center gap-2">
                {chartMode === 'composed' && <Activity size={18} className="text-cyan-400" />}
                {chartMode === 'throughput' && <Zap size={18} className="text-amber-400" />}
                {chartMode === 'accuracy' && <Target size={18} className="text-emerald-400" />}
                {chartMode === 'drift' && <TrendingUp size={18} className="text-red-400" />}
                {chartMode === 'composed' && 'System Overview'}
                {chartMode === 'throughput' && 'Traffic Flow (k req/s)'}
                {chartMode === 'accuracy' && 'Detection Metrics (%)'}
                {chartMode === 'drift' && 'Drift Profile Distance'}
              </h2>
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <span>Batches: {metrics.batch ?? 0}</span>
                <span>•</span>
                <span>Samples: {(metrics.seen ?? 0).toLocaleString()}</span>
                {metrics.drift_detected && (
                  <span className="text-red-400 animate-pulse flex items-center gap-1">
                    <AlertTriangle size={10} /> DRIFT DETECTED
                  </span>
                )}
              </div>
            </div>
            <div className="p-4 h-[400px]">
              {chartMode === 'composed' && <ComposedOverviewChart data={history} />}
              {chartMode === 'throughput' && <ThroughputChart data={history} />}
              {chartMode === 'accuracy' && <AccuracyChart data={history} />}
              {chartMode === 'drift' && <DriftChart data={history} />}
            </div>
          </div>

          {/* Feature Importance Panel */}
          <div className="bg-slate-900/50 rounded-2xl border border-slate-800">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <h2 className="text-lg font-bold flex items-center gap-2">
                <BarChart3 size={18} className="text-violet-400" />
                Top Feature Importance (Live)
              </h2>
              <span className="text-xs text-slate-500">Updates every 1.5s</span>
            </div>
            <div className="p-4">
              <div className="space-y-3">
                {topFeatures.map(([feature, importance], i) => (
                  <div key={feature} className="group">
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-slate-300 font-mono truncate max-w-[200px]">{feature}</span>
                      <span className={`font-bold ${driftFeatures.includes(feature) ? 'text-red-400' : 'text-cyan-400'}`}>
                        {(importance * 100).toFixed(1)}%
                        {driftFeatures.includes(feature) && <AlertTriangle size={10} className="ml-1 inline" />}
                      </span>
                    </div>
                    <div className="h-3 bg-slate-800 rounded-full overflow-hidden">
                      <div 
                        className="h-full rounded-full transition-all duration-500 ease-out"
                        style={{ 
                          width: `${Math.min(100, importance * 150)}%`,
                          background: driftFeatures.includes(feature) 
                            ? 'linear-gradient(90deg, #ef4444, #f87171)'
                            : 'linear-gradient(90deg, #06b6d4, #22d3ee)',
                          boxShadow: driftFeatures.includes(feature) 
                            ? '0 0 10px rgba(239, 68, 68, 0.6)'
                            : '0 0 8px rgba(6, 182, 212, 0.5)'
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Right Sidebar */}
        <div className="col-span-12 lg:col-span-4 space-y-4">
          {/* Live Threats */}
          <div className="bg-slate-900/50 rounded-2xl border border-slate-800">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <h2 className="text-lg font-bold flex items-center gap-2">
                <AlertTriangle size={18} className="text-amber-400" />
                Live Threat Feed
              </h2>
              <span className="text-xs text-slate-500">{alerts.length} events</span>
            </div>
            <div className="p-4 max-h-[350px] overflow-y-auto space-y-3">
              {alerts.slice(0, 20).map((a, i) => (
                <div 
                  key={i} 
                  className={`p-3 rounded-xl border transition-all ${
                    a.severity === 'high' 
                      ? 'bg-red-950/30 border-red-900/30' 
                      : 'bg-amber-950/30 border-amber-900/30'
                  }`}
                >
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="text-slate-400 font-mono">[{a.timestamp}]</span>
                    <span className={`px-2 py-0.5 rounded-full text-xs font-bold ${
                      a.severity === 'high' 
                        ? 'bg-red-950/50 text-red-400 border border-red-900/30'
                        : 'bg-amber-950/50 text-amber-400 border border-amber-900/30'
                    }`}>
                      {a.severity.toUpperCase()}
                    </span>
                  </div>
                  <p className="text-sm text-slate-100">{a.msg}</p>
                  {a.batch && <p className="text-xs text-slate-500 mt-1">Batch #{a.batch}</p>}
                </div>
              ))}
              {alerts.length === 0 && (
                <div className="text-center text-slate-600 py-8">
                  <ShieldCheck className="mx-auto text-slate-700 mb-2" size={32} />
                  <p className="text-sm">All quiet. No active threats.</p>
                </div>
              )}
            </div>
          </div>

          {/* System Status */}
          <div className="bg-slate-900/50 rounded-2xl border border-slate-800">
            <div className="p-4 border-b border-slate-800">
              <h2 className="text-lg font-bold flex items-center gap-2">
                <Server size={18} className="text-emerald-400" />
                System Status
              </h2>
            </div>
            <div className="p-4 space-y-3">
              {[
                { label: 'Model Status', value: metrics.drift_detected ? 'ADAPTING' : 'HEALTHY', icon: Shield, color: metrics.drift_detected ? 'text-amber-400' : 'text-green-400', bg: metrics.drift_detected ? 'bg-amber-950/30' : 'bg-green-950/30' },
                { label: 'Drift Detector', value: 'KSWIN ACTIVE', icon: Activity, color: 'text-cyan-400', bg: 'bg-cyan-950/30' },
                { label: 'Data Pipeline', value: 'STREAMING', icon: Wifi, color: 'text-amber-400', bg: 'bg-amber-950/30' },
                { label: 'API Latency', value: '< 12ms', icon: Cpu, color: 'text-violet-400', bg: 'bg-violet-950/30' },
                { label: 'Memory Usage', value: '247 MB', icon: MemoryStick, color: 'text-blue-400', bg: 'bg-blue-950/30' },
                { label: 'Disk I/O', value: '12 MB/s', icon: HardDrive, color: 'text-orange-400', bg: 'bg-orange-950/30' },
                { label: 'Network In', value: '1.2 Gbps', icon: Network, color: 'text-pink-400', bg: 'bg-pink-950/30' },
                { label: 'Uptime', value: '72h 14m', icon: RefreshCw, color: 'text-slate-400', bg: 'bg-slate-950/30' },
              ].map((item, i) => (
                <div key={i} className="flex items-center justify-between p-3 rounded-xl border border-slate-800/50 hover:border-slate-700 transition-colors">
                  <div className="flex items-center gap-3">
                    <div className={`p-2 rounded-lg ${item.bg} border ${item.color}/30`}>
                      <item.icon className={item.color} size={18} />
                    </div>
                    <span className="text-sm text-slate-400">{item.label}</span>
                  </div>
                  <span className="font-mono font-bold text-sm">{item.value}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Attack Timeline Mini-Chart */}
          <div className="bg-slate-900/50 rounded-2xl border border-slate-800">
            <div className="p-4 border-b border-slate-800">
              <h2 className="text-lg font-bold flex items-center gap-2">
                <Activity size={18} className="text-red-400" />
                Attack Timeline (Last 50 Batches)
              </h2>
            </div>
            <div className="p-4 h-48">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={history.slice(-50)} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis type="number" stroke="#334155" tick={{ fill: '#64748b' }} domain={[0, 'auto']} />
                  <YAxis type="category" dataKey="time" stroke="#334155" tick={{ fill: '#64748b' }} width={50} />
                  <Tooltip contentStyle={{backgroundColor: '#0f172a', borderColor: '#334155'}} />
                  <Bar dataKey="attack_rate" fill="#ef4444" radius={[0, 4, 4, 0]} maxBarSize={12} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ title, value, trend, trendUp, icon, sparkline, sparkColor, alert }: any) {
  return (
    <div className={`bg-slate-900/50 p-5 rounded-2xl border transition-all ${alert ? 'border-red-900/50 animate-pulse' : 'border-slate-800 hover:border-slate-700'}`}>
      <div className="flex items-start justify-between">
        <div className="flex-1 min-w-0">
          <p className="text-slate-500 text-xs uppercase font-bold tracking-wide truncate">{title}</p>
          <p className="text-2xl md:text-3xl font-black mt-1 truncate">{value}</p>
          <div className="flex items-center gap-2 mt-2">
            <span className={`text-xs font-medium ${trendUp ? 'text-green-400' : 'text-red-400'}`}>
              {trendUp ? <TrendingUp size={10} /> : <TrendingDown size={10} />}
              {trend}
            </span>
            {sparkline && sparkline.length > 1 && (
              <Sparkline data={sparkline} color={sparkColor} />
            )}
          </div>
        </div>
        <div className="p-3 bg-slate-800 rounded-xl ml-4 flex-shrink-0">{icon}</div>
      </div>
    </div>
  );
}

function Sparkline({ data, color }: any) {
  if (!data.length) return null;
  const min = Math.min(...data);
  const max = Math.max(...data);
  const range = max - min || 1;
  const points = data.map((v, i) => ({
    x: (i / (data.length - 1)) * 100,
    y: 100 - ((v - min) / range) * 100
  }));
  const path = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
  return (
    <svg width="60" height="24" viewBox="0 0 100 40" className="ml-2">
      <defs>
        <linearGradient id="sparkGradient" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.3" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={path} stroke={color} strokeWidth="1.5" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      <path d={path} stroke={color} strokeWidth="1.5" fill="url(#sparkGradient)" fillOpacity="0.3" />
    </svg>
  );
}

function ComposedOverviewChart({ data }: any) {
  if (!data.length) return <div className="h-full flex items-center justify-center text-slate-600">Waiting for data...</div>;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis dataKey="time" stroke="#64748b" tick={{ fill: '#64748b' }} interval="preserveStartEnd" tickFormatter={(v) => v.slice(-5)} />
        <YAxis yAxisId="left" stroke="#64748b" tick={{ fill: '#64748b' }} domain={[0, 110]} />
        <YAxis yAxisId="right" orientation="right" stroke="#64748b" tick={{ fill: '#64748b' }} domain={[0, 'auto']} />
        <Tooltip contentStyle={{backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px'}} />
        <Legend />
        <Area yAxisId="left" type="monotone" dataKey="throughput" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.1} strokeWidth={2} name="Throughput (k/s)" />
        <Line yAxisId="left" type="monotone" dataKey="accuracy" stroke="#06b6d4" strokeWidth={2} dot={false} name="Accuracy (%)" />
        <Line yAxisId="left" type="monotone" dataKey="f1" stroke="#22c55e" strokeWidth={2} dot={false} name="F1 (%)" />
        <Line yAxisId="right" type="monotone" dataKey="drift_distance" stroke="#ef4444" strokeWidth={2} dot={false} strokeDasharray="5 5" name="Drift Distance (x100)" />
        {data.map((d: any, i: number) => d.adapted && (
          <Cell key={`adapt-${i}`} x={i} y={0} width={10} height={200} fill="#22c55e" fillOpacity={0.15} />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function ThroughputChart({ data }: any) {
  if (!data.length) return <div className="h-full flex items-center justify-center text-slate-600">Waiting for data...</div>;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="tpGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#f59e0b" stopOpacity={0.3}/>
            <stop offset="95%" stopColor="#f59e0b" stopOpacity={0}/>
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis dataKey="time" stroke="#64748b" tick={{ fill: '#64748b' }} interval="preserveStartEnd" tickFormatter={(v) => v.slice(-5)} />
        <YAxis stroke="#64748b" tick={{ fill: '#64748b' }} />
        <Tooltip contentStyle={{backgroundColor: '#0f172a', borderColor: '#334155'}} formatter={(v: number) => [v.toFixed(1), 'k req/s']} />
        <Area type="monotone" dataKey="throughput" stroke="#f59e0b" fillOpacity={1} fill="url(#tpGrad)" strokeWidth={2} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

function AccuracyChart({ data }: any) {
  if (!data.length) return <div className="h-full flex items-center justify-center text-slate-600">Waiting for data...</div>;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis dataKey="time" stroke="#64748b" tick={{ fill: '#64748b' }} interval="preserveStartEnd" tickFormatter={(v) => v.slice(-5)} />
        <YAxis stroke="#64748b" tick={{ fill: '#64748b' }} domain={[90, 100]} />
        <Tooltip contentStyle={{backgroundColor: '#0f172a', borderColor: '#334155'}} />
        <Legend />
        <Line type="monotone" dataKey="accuracy" stroke="#06b6d4" strokeWidth={2} dot={false} name="Accuracy" />
        <Line type="monotone" dataKey="precision" stroke="#a855f7" strokeWidth={2} dot={false} strokeDasharray="5 5" name="Precision" />
        <Line type="monotone" dataKey="recall" stroke="#ec4899" strokeWidth={2} dot={false} strokeDasharray="3 3" name="Recall" />
        <Line type="monotone" dataKey="f1" stroke="#22c55e" strokeWidth={2} dot={false} name="F1" />
      </LineChart>
    </ResponsiveContainer>
  );
}

function DriftChart({ data }: any) {
  if (!data.length) return <div className="h-full flex items-center justify-center text-slate-600">Waiting for data...</div>;
  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="driftGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#ef4444" stopOpacity={0.3}/>
            <stop offset="95%" stopColor="#ef4444" stopOpacity={0}/>
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis dataKey="time" stroke="#64748b" tick={{ fill: '#64748b' }} interval="preserveStartEnd" tickFormatter={(v) => v.slice(-5)} />
        <YAxis stroke="#64748b" tick={{ fill: '#64748b' }} />
        <Tooltip contentStyle={{backgroundColor: '#0f172a', borderColor: '#334155'}} />
        <Area type="monotone" dataKey="drift_distance" stroke="#ef4444" fillOpacity={1} fill="url(#driftGrad)" strokeWidth={2} name="Profile Distance" />
        {data.map((d: any, i: number) => d.adapted && (
          <div key={`mark-${i}`} style={{ position: 'absolute', left: `${(i / (data.length - 1)) * 100}%`, top: 0, bottom: 0, width: '2px', background: '#22c55e', opacity: 0.5 }} />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}