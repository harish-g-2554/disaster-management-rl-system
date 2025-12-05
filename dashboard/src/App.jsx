import React, { useState, useEffect } from 'react';
import {
  Box,
  Container,
  Grid,
  Paper,
  Typography,
  AppBar,
  Toolbar,
  Button,
  Card,
  CardContent,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Chip,
  LinearProgress,
  Alert
} from '@mui/material';
import {
  PlayArrow,
  Stop,
  Settings,
  Assessment,
  Map,
  Timeline
} from '@mui/icons-material';
import { io } from 'socket.io-client';
import axios from 'axios';
import DisasterMap from './components/DisasterMap';
import MetricsDashboard from './components/MetricsDashboard';
import TrainingProgress from './components/TrainingProgress';
import ResourcePanel from './components/ResourcePanel';
import './App.css';

const API_URL = 'http://localhost:5000';
const socket = io(API_URL);

function App() {
  const [simulationRunning, setSimulationRunning] = useState(false);
  const [scenario, setScenario] = useState('earthquake');
  const [scenarios, setScenarios] = useState([]);
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [currentState, setCurrentState] = useState(null);
  const [metrics, setMetrics] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Load available scenarios and models
  useEffect(() => {
    loadScenarios();
    loadModels();
  }, []);

  // Setup socket listeners
  useEffect(() => {
    socket.on('connect', () => {
      console.log('Connected to server');
    });

    socket.on('simulation_update', (data) => {
      setCurrentState(data);
      if (data.info) {
        setMetrics(data.info);
      }
    });

    socket.on('episode_end', (data) => {
      console.log('Episode ended:', data);
    });

    return () => {
      socket.off('connect');
      socket.off('simulation_update');
      socket.off('episode_end');
    };
  }, []);

  const loadScenarios = async () => {
    try {
      const response = await axios.get(`${API_URL}/api/scenarios`);
      setScenarios(response.data.scenarios);
    } catch (err) {
      console.error('Failed to load scenarios:', err);
    }
  };

  const loadModels = async () => {
    try {
      const response = await axios.get(`${API_URL}/api/models`);
      setModels(response.data.models);
    } catch (err) {
      console.error('Failed to load models:', err);
    }
  };

  const startSimulation = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await axios.post(`${API_URL}/api/simulation/start`, {
        scenario: scenario,
        model_path: selectedModel,
        speed: 1.0
      });
      setSimulationRunning(true);
      setCurrentState(response.data.initial_state);
    } catch (err) {
      setError('Failed to start simulation: ' + err.message);
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const stopSimulation = async () => {
    try {
      await axios.post(`${API_URL}/api/simulation/stop`);
      setSimulationRunning(false);
      setCurrentState(null);
    } catch (err) {
      setError('Failed to stop simulation: ' + err.message);
      console.error(err);
    }
  };

  return (
    <Box sx={{ flexGrow: 1, minHeight: '100vh', bgcolor: '#0a1929' }}>
      <AppBar position="static" sx={{ bgcolor: '#001e3c' }}>
        <Toolbar>
          <Typography variant="h5" component="div" sx={{ flexGrow: 1, fontWeight: 'bold' }}>
            🚨 Disaster Resource Allocation System
          </Typography>
          <Chip 
            label={simulationRunning ? 'RUNNING' : 'STOPPED'} 
            color={simulationRunning ? 'success' : 'default'}
            sx={{ mr: 2 }}
          />
          <Button color="inherit" startIcon={<Assessment />}>
            Metrics
          </Button>
          <Button color="inherit" startIcon={<Settings />}>
            Settings
          </Button>
        </Toolbar>
      </AppBar>

      <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
        {error && (
          <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 2 }}>
            {error}
          </Alert>
        )}

        {/* Control Panel */}
        <Paper sx={{ p: 3, mb: 3, bgcolor: '#0a1929', color: 'white' }}>
          <Typography variant="h6" gutterBottom>
            Simulation Controls
          </Typography>
          <Grid container spacing={2} alignItems="center">
            <Grid item xs={12} md={3}>
              <FormControl fullWidth>
                <InputLabel sx={{ color: 'white' }}>Scenario</InputLabel>
                <Select
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value)}
                  disabled={simulationRunning}
                  sx={{ color: 'white' }}
                >
                  {scenarios.map((s) => (
                    <MenuItem key={s.name} value={s.name}>
                      {s.display_name}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
            </Grid>
            
            <Grid item xs={12} md={4}>
              <FormControl fullWidth>
                <InputLabel sx={{ color: 'white' }}>Model (Optional)</InputLabel>
                <Select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                  disabled={simulationRunning}
                  sx={{ color: 'white' }}
                >
                  <MenuItem value="">
                    <em>Random Policy</em>
                  </MenuItem>
                  {models.map((m) => (
                    <MenuItem key={m.path} value={m.path}>
                      {m.name}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>
            </Grid>

            <Grid item xs={12} md={3}>
              {!simulationRunning ? (
                <Button
                  variant="contained"
                  color="success"
                  startIcon={<PlayArrow />}
                  onClick={startSimulation}
                  disabled={loading}
                  fullWidth
                  size="large"
                >
                  Start Simulation
                </Button>
              ) : (
                <Button
                  variant="contained"
                  color="error"
                  startIcon={<Stop />}
                  onClick={stopSimulation}
                  fullWidth
                  size="large"
                >
                  Stop Simulation
                </Button>
              )}
            </Grid>
          </Grid>
          {loading && <LinearProgress sx={{ mt: 2 }} />}
        </Paper>

        {/* Main Dashboard */}
        <Grid container spacing={3}>
          {/* Disaster Map */}
          <Grid item xs={12} lg={8}>
            <Paper sx={{ p: 2, height: 600, bgcolor: '#0a1929' }}>
              <Typography variant="h6" gutterBottom color="white">
                <Map sx={{ mr: 1, verticalAlign: 'middle' }} />
                Live Disaster Map
              </Typography>
              <DisasterMap 
                state={currentState} 
                scenario={scenario}
                height={520}
              />
            </Paper>
          </Grid>

          {/* Metrics Panel */}
          <Grid item xs={12} lg={4}>
            <MetricsDashboard metrics={metrics} />
          </Grid>

          {/* Resource Status */}
          <Grid item xs={12} md={6}>
            <ResourcePanel state={currentState} />
          </Grid>

          {/* Performance Chart */}
          <Grid item xs={12} md={6}>
            <TrainingProgress metrics={metrics} />
          </Grid>
        </Grid>
      </Container>
    </Box>
  );
}

export default App;
