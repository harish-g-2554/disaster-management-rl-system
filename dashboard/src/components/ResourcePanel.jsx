import React from 'react';
import {
  Paper,
  Typography,
  Box,
  List,
  ListItem,
  ListItemText,
  Chip,
} from '@mui/material';
import {
  LocalHospital,
  LocalFireDepartment,
  Group,
} from '@mui/icons-material';

const ResourceItem = ({ name, available, total, icon, color }) => (
  <ListItem
    sx={{
      bgcolor: 'background.default',
      borderRadius: 1,
      mb: 1,
      border: '1px solid',
      borderColor: 'divider',
    }}
  >
    <Box sx={{ color, mr: 2 }}>{icon}</Box>
    <ListItemText
      primary={name}
      secondary={`${available} / ${total} available`}
    />
    <Chip
      label={`${((available / total) * 100).toFixed(0)}%`}
      size="small"
      color={available > total * 0.5 ? 'success' : available > 0 ? 'warning' : 'error'}
    />
  </ListItem>
);

const ResourcePanel = ({ resources }) => {
  if (!resources) {
    return (
      <Paper sx={{ p: 3 }}>
        <Typography variant="body1" color="text.secondary">
          No resource data available
        </Typography>
      </Paper>
    );
  }

  const resourceConfig = {
    ambulances: { icon: <LocalHospital />, color: 'error.main', name: 'Ambulances' },
    fire_trucks: { icon: <LocalFireDepartment />, color: 'warning.main', name: 'Fire Trucks' },
    rescue_teams: { icon: <Group />, color: 'info.main', name: 'Rescue Teams' },
  };

  return (
    <Paper sx={{ p: 3 }}>
      <Typography variant="h6" gutterBottom>
        🚑 Resource Allocation
      </Typography>
      <List sx={{ mt: 2 }}>
        {Object.entries(resourceConfig).map(([key, config]) => (
          <ResourceItem
            key={key}
            name={config.name}
            available={resources[`${key}_available`] || 0}
            total={resources[`${key}_total`] || 0}
            icon={config.icon}
            color={config.color}
          />
        ))}
      </List>
    </Paper>
  );
};

export default ResourcePanel;
