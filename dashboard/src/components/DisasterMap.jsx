import React, { useEffect, useRef } from 'react';
import { Box, Paper, Typography } from '@mui/material';

const DisasterMap = ({ state, scenario }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!state || !state.observation || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;

    // Clear canvas
    ctx.fillStyle = '#0a1929';
    ctx.fillRect(0, 0, width, height);

    try {
      // Get map data from state
      const obs = state.observation;
      
      // Assume maps are in the observation
      let casualtyMap = null;
      let disasterMap = null;
      let resourceMap = null;

      // Try to extract maps from observation
      if (obs.casualty_map) casualtyMap = obs.casualty_map;
      if (obs.disaster_intensity) disasterMap = obs.disaster_intensity;
      if (obs.disaster_map) disasterMap = obs.disaster_map;
      
      // If we have any map data, render it
      if (casualtyMap || disasterMap) {
        const mapData = casualtyMap || disasterMap;
        const size = Math.sqrt(mapData.length);
        const cellWidth = width / size;
        const cellHeight = height / size;

        for (let i = 0; i < size; i++) {
          for (let j = 0; j < size; j++) {
            const value = mapData[i * size + j] || 0;
            const x = j * cellWidth;
            const y = i * cellHeight;

            // Color based on value
            let color;
            if (casualtyMap) {
              // Casualties: red scale
              const intensity = Math.min(value / 10, 1);
              color = `rgba(239, 68, 68, ${intensity})`;
            } else {
              // Disaster: orange/yellow scale
              const intensity = Math.min(value, 1);
              color = `rgba(245, 158, 11, ${intensity})`;
            }

            ctx.fillStyle = color;
            ctx.fillRect(x, y, cellWidth, cellHeight);

            // Grid lines
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
            ctx.strokeRect(x, y, cellWidth, cellHeight);
          }
        }
      }

      // Draw resource positions if available
      if (obs.resource_positions && Array.isArray(obs.resource_positions)) {
        obs.resource_positions.forEach((pos, idx) => {
          if (pos && pos.length >= 2) {
            const x = (pos[1] / 100) * width;
            const y = (pos[0] / 100) * height;
            
            // Draw resource marker
            ctx.fillStyle = obs.resource_availability?.[idx] ? '#10b981' : '#ef4444';
            ctx.beginPath();
            ctx.arc(x, y, 5, 0, 2 * Math.PI);
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        });
      }

    } catch (error) {
      console.error('Error rendering map:', error);
      ctx.fillStyle = '#fff';
      ctx.font = '14px sans-serif';
      ctx.fillText('Error rendering map', 10, height / 2);
    }
  }, [state]);

  if (!state) {
    return (
      <Paper sx={{ p: 3, height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <Typography variant="body1" color="text.secondary">
          No simulation data available
        </Typography>
      </Paper>
    );
  }

  return (
    <Paper sx={{ p: 2, height: '100%' }}>
      <Typography variant="h6" gutterBottom>
        🗺️ Disaster Map - {scenario?.toUpperCase()}
      </Typography>
      <Box
        sx={{
          width: '100%',
          height: 400,
          bgcolor: 'background.default',
          borderRadius: 1,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          position: 'relative',
          overflow: 'hidden',
        }}
      >
        <canvas
          ref={canvasRef}
          width={600}
          height={400}
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'contain',
          }}
        />
      </Box>
    </Paper>
  );
};

export default DisasterMap;
