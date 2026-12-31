import React from 'react';
import { ThreatFeed } from './ThreatFeed';

export default function Dashboard() {
  return (
    <div className="min-h-screen bg-black text-white p-6">
      <header className="mb-8">
        <h1 className="text-3xl font-extrabold text-blue-500">SOC OPERATIONAL CONSOLE</h1>
      </header>
      
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="col-span-2">
            {/* Network Map / Main Charts Placeholder */}
            <div className="h-96 bg-gray-900 rounded-lg border border-gray-700 flex items-center justify-center text-gray-500">
                Network Visualizer Area
            </div>
        </div>
        
        <div className="h-96">
            <ThreatFeed />
        </div>
      </div>
    </div>
  );
}
