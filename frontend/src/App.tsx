import React, { useState, useEffect, useRef } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { Play, Activity, Server, Cpu, Database, Network, History } from 'lucide-react';
import './index.css';

interface TelemetryData {
  round: number;
  accuracy: number;
  loss: number;
}

interface HistoryEntry {
  timestamp: string;
  noise_multiplier: number;
  final_accuracy: number;
  final_loss: number;
}

export default function App() {
  const [telemetry, setTelemetry] = useState<TelemetryData[]>([]);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [noise, setNoise] = useState(0.01);
  const [status, setStatus] = useState<"OFFLINE" | "AWAITING QUORUM" | "TRAINING" | "COMPLETED">("OFFLINE");

  const [apiUrl, setApiUrl] = useState<string>(process.env.REACT_APP_API_URL || 'http://localhost:8000');
  const [wsUrl, setWsUrl] = useState<string>(process.env.REACT_APP_WS_URL || 'ws://localhost:8000');

  const logsEndRef = useRef<HTMLDivElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pollIntervalRef = useRef<number | null>(null);

  // Auto-scroll the terminal
  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  // Connect to the WebSocket Logger
  const connectLogs = () => {
    if (wsRef.current) return;
    
    // Explicitly target the FastAPI uvicorn backend
    const ws = new WebSocket(`${wsUrl}/ws/logs`);
    
    ws.onopen = () => {
      setStatus(prev => prev === "OFFLINE" ? "AWAITING QUORUM" : prev);
      setLogs(l => [...l, "[SYSTEM] WebSocket connection established."]);
    };

    ws.onmessage = (event) => {
      const msg = event.data;
      setLogs(prev => [...prev.slice(-100), msg]); // Keep last 100 logs
      
      if (msg.includes("client updates...")) setStatus("TRAINING");
      if (msg.includes("Federation completed")) setStatus("COMPLETED");
    };

    ws.onclose = () => {
      setStatus("OFFLINE");
      wsRef.current = null;
    };

    wsRef.current = ws;
  };

  const fetchTelemetry = async () => {
    try {
      const res = await fetch(`${apiUrl}/api/telemetry`);
      if (res.ok) {
        const data = await res.json();
        setTelemetry(data);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const fetchHistory = async () => {
    try {
      const res = await fetch(`${apiUrl}/api/history`);
      if (res.ok) {
        setHistory(await res.json());
      }
    } catch (e) {
      console.error(e);
    }
  };

  // Poll for metrics CSV updates from the API
  useEffect(() => {
    fetchHistory();
    if (status === "TRAINING" || status === "COMPLETED") {
       if (!pollIntervalRef.current) {
         //@ts-ignore
         pollIntervalRef.current = window.setInterval(fetchTelemetry, 2000);
       }
    } else {
       if (pollIntervalRef.current) {
         clearInterval(pollIntervalRef.current);
         pollIntervalRef.current = null;
       }
    }
    return () => {
      if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
    }
  }, [status]);


  const handleStart = async () => {
    connectLogs();
    setStatus("AWAITING QUORUM");
    setLogs(l => [...l, `[SYSTEM] Booting Client Workers... DP Noise σ = ${noise}`]);
    
    try {
      await fetch(`${apiUrl}/api/simulation/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ noise_multiplier: noise })
      });
    } catch (e) {
      setLogs(l => [...l, `[ERROR] Failed to contact server: ${e}`]);
    }
  };

  // Colorize log lines
  const renderLogLine = (line: string, idx: number) => {
    let color = 'text-gray-400';
    if (line.includes('[SYSTEM]')) color = 'text-neon-blue font-bold';
    else if (line.includes('SERVER')) color = 'text-neon-green font-bold';
    else if (line.includes('CLIENT 0')) color = 'text-purple-400';
    else if (line.includes('CLIENT 1')) color = 'text-yellow-400';
    else if (line.includes('CLIENT 2')) color = 'text-pink-400';
    else if (line.toLowerCase().includes('error')) color = 'text-red-500';

    return <div key={idx} className={`${color} break-all font-mono text-[11px] mb-1`}>{line}</div>;
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200 p-6 font-sans selection:bg-neon-green/30 selection:text-neon-green">
      
      {/* HEADER */}
      <header className="flex items-center justify-between border-b border-slate-800 pb-4 mb-6">
        <div className="flex flex-col">
          <div className="flex items-center gap-3">
            <Network className="w-8 h-8 text-neon-green" />
            <h1 className="text-2xl font-bold tracking-tight">FedNet <span className="font-light text-slate-500">Mission Control</span></h1>
          </div>
          <p className="text-slate-500 text-sm mt-1">Decentralized Orchestration Protocol</p>
        </div>
        
        <div className="flex items-center gap-3 bg-slate-900 px-4 py-2 rounded-full border border-slate-800">
          <Activity className={`w-4 h-4 ${status === 'OFFLINE' ? 'text-slate-500' : 'text-neon-green animate-pulse'}`} />
          <span className="text-sm font-medium tracking-wide">
            STATUS: <span className={
              status === 'OFFLINE' ? 'text-slate-500' : 
              status === 'COMPLETED' ? 'text-neon-blue' : 'text-neon-green'
            }>{status}</span>
          </span>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* LEFT COLUMN: Controls & Topology */}
        <div className="space-y-6">
          
          {/* Controls */}
          <div className="bg-slate-900/50 rounded-xl border border-slate-800 p-5 backdrop-blur-sm shadow-xl">
            <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-4 flex items-center gap-2">
              <Cpu className="w-4 h-4" /> Parameters
            </h2>
            
            <div className="space-y-5">
              <div>
                <label className="text-xs text-slate-500 font-medium mb-1 block">
                  Differential Privacy Variance (σ : {noise})
                </label>
                <input 
                  type="range" 
                  min="0" max="0.1" step="0.005" 
                  value={noise} 
                  onChange={(e) => setNoise(parseFloat(e.target.value))}
                  className="w-full accent-neon-green bg-slate-800 rounded-lg appearance-none h-2 cursor-pointer"
                  disabled={status === 'TRAINING'}
                />
              </div>

              <div className="flex gap-4">
                <div className="flex-1">
                  <label className="text-xs text-slate-500 block mb-1">Active Clients</label>
                  <div className="bg-slate-800 text-slate-300 px-3 py-2 rounded-lg text-sm font-mono border border-slate-700">3 Nodes</div>
                </div>
                <div className="flex-1">
                  <label className="text-xs text-slate-500 block mb-1">Comm Rounds</label>
                  <div className="bg-slate-800 text-slate-300 px-3 py-2 rounded-lg text-sm font-mono border border-slate-700">5 Rounds</div>
                </div>
              </div>

              <button 
                onClick={handleStart}
                disabled={status === 'TRAINING' || status === 'AWAITING QUORUM'}
                className="w-full bg-neon-green text-slate-950 font-bold py-3 rounded-lg flex items-center justify-center gap-2 hover:bg-[#2fe010] transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <Play className="w-5 h-5 fill-slate-950 stroke-slate-950" />
                INITIALIZE FEDERATION
              </button>
            </div>
          </div>

          {/* Topology */}
          <div className="bg-slate-900/50 rounded-xl border border-slate-800 p-5 backdrop-blur-sm h-48 flex flex-col justify-between">
            <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-2">
              <Database className="w-4 h-4" /> Edge Topology
            </h2>
            
            <div className="flex justify-between items-center px-4 relative mt-4">
              {/* Server */}
              <div className="flex flex-col items-center gap-2 z-10 w-1/4">
                <div className={`w-12 h-12 bg-slate-800 rounded border ${status !== 'OFFLINE' ? 'border-neon-green shadow-[0_0_15px_rgba(57,255,20,0.2)]' : 'border-slate-700'} flex items-center justify-center transition-all duration-500`}>
                  <Server className={`w-6 h-6 ${status !== 'OFFLINE' ? 'text-neon-green' : 'text-slate-600'}`} />
                </div>
                <span className="text-[10px] text-slate-400 font-mono">AGGREGATOR</span>
              </div>
              
              {/* Lines */}
              <div className="absolute left-1/4 right-1/4 h-px border-t border-dashed border-slate-700 z-0 flex flex-col justify-between h-24 my-auto top-0 bottom-0">
                  <div className={`h-px w-full ${status === 'TRAINING' ? 'bg-gradient-to-r from-neon-green to-purple-400 opacity-50' : ''}`}></div>
                  <div className={`h-px w-full ${status === 'TRAINING' ? 'bg-gradient-to-r from-neon-green to-yellow-400 opacity-50' : ''}`}></div>
                  <div className={`h-px w-full ${status === 'TRAINING' ? 'bg-gradient-to-r from-neon-green to-pink-400 opacity-50' : ''}`}></div>
              </div>

              {/* Clients */}
              <div className="flex flex-col gap-3 z-10 w-1/4 items-end justify-center h-24 my-auto">
                {[0, 1, 2].map(c => (
                  <div key={c} className="flex items-center gap-2">
                    <span className={`text-[10px] ${status === 'TRAINING' ? 'text-slate-300' : 'text-slate-600'} font-mono transition-colors`}>NODE_{c}</span>
                    <div className={`w-3 h-3 rounded-full border ${status === 'TRAINING' ? 'border-neon-green bg-neon-green/20 shadow-[0_0_8px_rgba(57,255,20,0.5)]' : 'border-slate-700 bg-slate-800'} transition-all`}></div>
                  </div>
                ))}
              </div>
            </div>
          </div>
          
          {/* History */}
          <div className="bg-slate-900/50 rounded-xl border border-slate-800 p-5 backdrop-blur-sm shadow-xl flex-1 flex flex-col max-h-[22rem]">
            <h2 className="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-4 flex items-center gap-2">
              <History className="w-4 h-4" /> Run History
            </h2>
            <div className="space-y-3 overflow-y-auto pr-2 custom-scrollbar flex-1">
              {history.length === 0 ? (
                <div className="text-slate-600 italic text-[11px]">No history recorded yet.</div>
              ) : (
                [...history].reverse().map((run, idx) => (
                  <div key={idx} className="flex justify-between items-center text-xs border border-slate-800 bg-slate-800/50 p-3 rounded-lg">
                    <div className="text-slate-400 tracking-wide font-medium">
                      RUN {history.length - idx}
                      <span className="text-slate-600 block text-[9px] mt-1 font-mono">{new Date(run.timestamp).toLocaleTimeString()}</span>
                    </div>
                    <div className="text-center">
                      <span className="block text-slate-500 text-[9px] uppercase tracking-widest mb-1">Noise</span>
                      <span className="font-mono text-neon-blue font-bold">{run.noise_multiplier}</span>
                    </div>
                    <div className="text-right">
                      <span className="block text-slate-500 text-[9px] uppercase tracking-widest mb-1">Accuracy</span>
                      <span className="font-mono text-neon-green font-bold">{run.final_accuracy.toFixed(2)}%</span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Telemetry & Terminal */}
        <div className="lg:col-span-2 space-y-6 flex flex-col">
          
          {/* Charts */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 bg-slate-900/50 rounded-xl border border-slate-800 p-5 backdrop-blur-sm">
            <div className="h-64">
              <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Global Accuracy</h3>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={telemetry}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="round" tick={{fill: '#64748b', fontSize: 10}} tickLine={false} axisLine={{stroke: '#334155'}}/>
                  <YAxis domain={[0, 100]} tick={{fill: '#64748b', fontSize: 10}} unit="%" tickLine={false} axisLine={{stroke: '#334155'}} width={40}/>
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#020617', borderColor: '#1e293b', borderRadius: '8px', fontSize: '12px' }}
                    itemStyle={{ color: '#39ff14' }}
                    labelStyle={{ color: '#94a3b8' }}
                  />
                  <Line type="monotone" dataKey="accuracy" stroke="#39ff14" strokeWidth={3} dot={{r: 4, fill: '#020617', strokeWidth: 2}} activeDot={{r: 6}} animationDuration={1000} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            
            <div className="h-64">
              <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Average Loss</h3>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={telemetry}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="round" tick={{fill: '#64748b', fontSize: 10}} tickLine={false} axisLine={{stroke: '#334155'}}/>
                  <YAxis domain={['auto', 'auto']} tick={{fill: '#64748b', fontSize: 10}} tickLine={false} axisLine={{stroke: '#334155'}} width={40}/>
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#020617', borderColor: '#1e293b', borderRadius: '8px', fontSize: '12px' }}
                    itemStyle={{ color: '#00f3ff' }}
                    labelStyle={{ color: '#94a3b8' }}
                  />
                  <Line type="monotone" dataKey="loss" stroke="#00f3ff" strokeWidth={3} dot={{r: 4, fill: '#020617', strokeWidth: 2}} activeDot={{r: 6}} animationDuration={1000}/>
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Terminal */}
          <div className="bg-[#020617] rounded-xl border border-slate-800 p-4 h-full min-h-[16rem] shadow-inner overflow-hidden flex flex-col relative">
            <div className="absolute top-2 right-4 text-[9px] text-slate-600 font-mono tracking-widest border border-slate-800 px-2 py-1 rounded bg-slate-900/50 backdrop-blur-sm z-10">
              SOCKET::{wsUrl}/WS/LOGS
            </div>
            <div className="overflow-y-auto flex-1 font-mono text-sm leading-relaxed scroll-smooth pr-2 pt-2">
              {logs.length === 0 ? (
                <div className="text-slate-600 italic text-xs">No activity detected. Select "Initialize Federation" to begin the distributed sequence.</div>
              ) : (
                logs.map((log, i) => renderLogLine(log, i))
              )}
              <div ref={logsEndRef} />
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
