import React from 'react';
import { Paper, Typography, Box, LinearProgress } from '@mui/material';

const TrainingProgress = ({ progress }) => {
  if (!progress) {
    return (
      <Paper sx={{ p: 3 }}>
        <Typography variant="body1" color="text.secondary">
          No training in progress
        </Typography>
      </Paper>
    );
  }

  const percentage = ((progress.current_step || 0) / (progress.total_steps || 1)) * 100;

  return (
    <Paper sx={{ p: 3 }}>
      <Typography variant="h6" gutterBottom>
        🎯 Training Progress
      </Typography>
      <Box sx={{ mt: 2 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
          <Typography variant="body2" color="text.secondary">
            Step {progress.current_step || 0} / {progress.total_steps || 0}
          </Typography>
          <Typography variant="body2" fontWeight="bold">
            {percentage.toFixed(1)}%
          </Typography>
        </Box>
        <LinearProgress
          variant="determinate"
          value={percentage}
          sx={{ height: 8, borderRadius: 4 }}
        />
        {progress.episode_reward && (
          <Typography variant="body2" color="text.secondary" sx={{ mt: 2 }}>
            Last Episode Reward: {progress.episode_reward.toFixed(2)}
          </Typography>
        )}
      </Box>
    </Paper>
  );
};

export default TrainingProgress;
