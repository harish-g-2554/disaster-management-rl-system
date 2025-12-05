import React from 'react';
import { Paper, Typography, Box, Grid, Chip } from '@mui/material';
import {
  TrendingUp,
  LocalHospital,
  Warning,
  CheckCircle,
} from '@mui/icons-material';

const MetricCard = ({ title, value, icon, color }) => (
  <Box
    sx={{
      p: 2,
      bgcolor: 'background.paper',
      borderRadius: 2,
      border: '1px solid',
      borderColor: 'divider',
    }}
  >
    <Box sx={{ display: 'flex', alignItems: 'center', mb: 1 }}>
      <Box sx={{ color, mr: 1 }}>{icon}</Box>
      <Typography variant="caption" color="text.secondary">
        {title}
      </Typography>
    </Box>
    <Typography variant="h5" fontWeight="bold">
      {value}
    </Typography>
  </Box>
);

const MetricsDashboard = ({ metrics }) => {
  // Extract metrics from the nested info structure if present
  const data = metrics?.info || metrics || {};
  
  if (!data || Object.keys(data).length === 0) {
    return (
      <Paper sx={{ p: 3 }}>
        <Typography variant="body1" color="text.secondary">
          No metrics available
        </Typography>
      </Paper>
    );
  }

  return (
    <Paper sx={{ p: 3 }}>
      <Typography variant="h6" gutterBottom>
        📊 Performance Metrics
      </Typography>
      <Grid container spacing={2} sx={{ mt: 1 }}>
        <Grid item xs={12} sm={6} md={3}>
          <MetricCard
            title="Total Reward"
            value={data.total_reward?.toFixed(2) || '0.00'}
            icon={<TrendingUp />}
            color="primary.main"
          />
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <MetricCard
            title="Casualties Saved"
            value={data.casualties_saved || 0}
            icon={<CheckCircle />}
            color="success.main"
          />
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <MetricCard
            title="Casualties Lost"
            value={data.casualties_lost || 0}
            icon={<Warning />}
            color="error.main"
          />
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <MetricCard
            title="Resources Used"
            value={data.resources_used || 0}
            icon={<LocalHospital />}
            color="info.main"
          />
        </Grid>
      </Grid>
      
      {/* Additional Info */}
      <Box sx={{ mt: 2, display: 'flex', gap: 2, flexWrap: 'wrap' }}>
        <Typography variant="body2" color="text.secondary">
          Step: {data.step || 0}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Total Casualties: {data.total_casualties || 0}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Disaster Intensity: {(data.disaster_intensity || 0).toFixed(3)}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Active Resources: {data.resources_active || 0}/{data.total_resources || 33}
        </Typography>
      </Box>
    </Paper>
  );
};

export default MetricsDashboard;
