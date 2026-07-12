// src/components/Dashboard.tsx
import React, { useState, useEffect } from 'react';
import {
    Box,
    Card,
    CardContent,
    Typography,
    Grid,
    Button,
    Container,
    Paper,
    CircularProgress,
    Alert,
    AppBar,
    Toolbar,
    IconButton,
    Menu,
    MenuItem,
} from '@mui/material';
import DashboardIcon from '@mui/icons-material/Dashboard';
import FolderIcon from '@mui/icons-material/Folder';
import StorageIcon from '@mui/icons-material/Storage';
import ModelTrainingIcon from '@mui/icons-material/ModelTraining';
import AccountCircleIcon from '@mui/icons-material/AccountCircle';
import { useNavigate } from 'react-router-dom';
import { getProjects, getModels, getDatasets, logout } from '../api/client';

interface Project {
    id: number;
    name: string;
    description: string;
    created_at: string;
    created_by: string;
}

interface Model {
    id: number;
    name: string;
    model_type: string;
    status: string;
    accuracy: number;
    created_at: string;
}

interface Dataset {
    id: number;
    name: string;
    rows: number;
    columns: number;
    uploaded_at: string;
}

function Dashboard() {
    const navigate = useNavigate();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [projects, setProjects] = useState<Project[]>([]);
    const [models, setModels] = useState<Model[]>([]);
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [apiStatus, setApiStatus] = useState<string>('');

    useEffect(() => {
        fetchData();
    }, []);

    const fetchData = async () => {
        try {
            setLoading(true);
            setError(null);
            
            console.log('Fetching data from API...');
            const [projectsRes, modelsRes, datasetsRes] = await Promise.all([
                getProjects(),
                getModels(),
                getDatasets()
            ]);
            
            console.log('Projects response:', projectsRes.data);
            console.log('Models response:', modelsRes.data);
            console.log('Datasets response:', datasetsRes.data);
            
            setProjects(projectsRes.data.results || []);
            setModels(modelsRes.data.results || []);
            setDatasets(datasetsRes.data.results || []);
            setApiStatus('✅ Connected to API');
        } catch (err: any) {
            console.error('Error fetching data:', err);
            setError(err.message || 'Failed to fetch data from API. Make sure backend is running.');
            setApiStatus('❌ API Error: ' + (err.message || 'Connection failed'));
        } finally {
            setLoading(false);
        }
    };

    const handleMenu = (event: React.MouseEvent<HTMLElement>) => {
        setAnchorEl(event.currentTarget);
    };

    const handleClose = () => {
        setAnchorEl(null);
    };

    const handleLogout = () => {
        logout();
        navigate('/login');
    };

    if (loading) {
        return (
            <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '100vh' }}>
                <CircularProgress />
                <Typography sx={{ ml: 2 }}>Loading data from API...</Typography>
            </Box>
        );
    }

    return (
        <Box sx={{ flexGrow: 1 }}>
            <AppBar position="static">
                <Toolbar>
                    <DashboardIcon sx={{ mr: 2 }} />
                    <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
                        AutoML Agent
                    </Typography>
                    <Typography variant="caption" sx={{ mr: 2, color: 'rgba(255,255,255,0.7)' }}>
                        {apiStatus}
                    </Typography>
                    <IconButton
                        size="large"
                        onClick={handleMenu}
                        color="inherit"
                    >
                        <AccountCircleIcon />
                    </IconButton>
                    <Menu
                        anchorEl={anchorEl}
                        open={Boolean(anchorEl)}
                        onClose={handleClose}
                    >
                        <MenuItem onClick={handleLogout}>Logout</MenuItem>
                    </Menu>
                </Toolbar>
            </AppBar>

            <Container maxWidth="lg" sx={{ mt: 4, mb: 4 }}>
                {error && (
                    <Alert 
                        severity="error" 
                        sx={{ mb: 3 }} 
                        action={
                            <Button color="inherit" size="small" onClick={fetchData}>
                                Retry
                            </Button>
                        }
                    >
                        {error}
                    </Alert>
                )}

                {/* Stats Cards */}
                <Grid container spacing={3} sx={{ mb: 4 }}>
                    <Grid item xs={12} md={4}>
                        <Card>
                            <CardContent>
                                <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                                    <Box>
                                        <Typography color="text.secondary" gutterBottom>
                                            Projects
                                        </Typography>
                                        <Typography variant="h3">{projects.length}</Typography>
                                    </Box>
                                    <FolderIcon color="primary" sx={{ fontSize: 40 }} />
                                </Box>
                                <Button 
                                    variant="contained" 
                                    color="primary" 
                                    sx={{ mt: 2 }}
                                    onClick={() => navigate('/projects')}
                                >
                                    Manage Projects
                                </Button>
                            </CardContent>
                        </Card>
                    </Grid>
                    
                    <Grid item xs={12} md={4}>
                        <Card>
                            <CardContent>
                                <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                                    <Box>
                                        <Typography color="text.secondary" gutterBottom>
                                            Datasets
                                        </Typography>
                                        <Typography variant="h3">{datasets.length}</Typography>
                                    </Box>
                                    <StorageIcon color="secondary" sx={{ fontSize: 40 }} />
                                </Box>
                                <Button 
                                    variant="contained" 
                                    color="secondary" 
                                    sx={{ mt: 2 }}
                                    onClick={() => navigate('/datasets')}
                                >
                                    View Datasets
                                </Button>
                            </CardContent>
                        </Card>
                    </Grid>
                    
                    <Grid item xs={12} md={4}>
                        <Card>
                            <CardContent>
                                <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                                    <Box>
                                        <Typography color="text.secondary" gutterBottom>
                                            Models
                                        </Typography>
                                        <Typography variant="h3">{models.length}</Typography>
                                    </Box>
                                    <ModelTrainingIcon color="success" sx={{ fontSize: 40 }} />
                                </Box>
                                <Button 
                                    variant="contained" 
                                    color="success" 
                                    sx={{ mt: 2 }}
                                    onClick={() => navigate('/models')}
                                >
                                    Manage Models
                                </Button>
                            </CardContent>
                        </Card>
                    </Grid>
                </Grid>

                {/* Recent Projects */}
                <Paper sx={{ p: 3, mb: 3 }}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
                        <Typography variant="h5">Recent Projects</Typography>
                        <Button variant="outlined" onClick={() => navigate('/projects')}>
                            View All
                        </Button>
                    </Box>
                    {projects.length === 0 ? (
                        <Typography color="text.secondary" sx={{ py: 3, textAlign: 'center' }}>
                            No projects found. Create your first project!
                        </Typography>
                    ) : (
                        <Grid container spacing={2}>
                            {projects.slice(0, 3).map((project) => (
                                <Grid item xs={12} md={4} key={project.id}>
                                    <Card variant="outlined">
                                        <CardContent>
                                            <Typography variant="h6">{project.name}</Typography>
                                            <Typography variant="body2" color="text.secondary">
                                                {project.description || 'No description'}
                                            </Typography>
                                            <Typography variant="caption" sx={{ display: 'block', mt: 1 }}>
                                                Created: {new Date(project.created_at).toLocaleDateString()}
                                            </Typography>
                                            <Typography variant="caption" display="block">
                                                By: {project.created_by}
                                            </Typography>
                                        </CardContent>
                                    </Card>
                                </Grid>
                            ))}
                        </Grid>
                    )}
                </Paper>

                {/* Recent Models */}
                <Paper sx={{ p: 3 }}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
                        <Typography variant="h5">Recent Models</Typography>
                        <Button variant="outlined" onClick={() => navigate('/models')}>
                            View All
                        </Button>
                    </Box>
                    {models.length === 0 ? (
                        <Typography color="text.secondary" sx={{ py: 3, textAlign: 'center' }}>
                            No models found. Train your first model!
                        </Typography>
                    ) : (
                        <Grid container spacing={2}>
                            {models.slice(0, 3).map((model) => (
                                <Grid item xs={12} md={4} key={model.id}>
                                    <Card variant="outlined">
                                        <CardContent>
                                            <Typography variant="h6">{model.name}</Typography>
                                            <Typography variant="body2" color="text.secondary">
                                                Type: {model.model_type}
                                            </Typography>
                                            <Typography variant="body2" color="text.secondary">
                                                Status: 
                                                <span style={{ 
                                                    color: model.status === 'completed' ? 'green' : 
                                                           model.status === 'training' ? 'orange' : 'red',
                                                    fontWeight: 'bold'
                                                }}>
                                                    {' '}{model.status}
                                                </span>
                                            </Typography>
                                            {model.accuracy && (
                                                <Typography variant="body2" color="success.main">
                                                    Accuracy: {(model.accuracy * 100).toFixed(2)}%
                                                </Typography>
                                            )}
                                            <Typography variant="caption" sx={{ display: 'block', mt: 1 }}>
                                                Created: {new Date(model.created_at).toLocaleDateString()}
                                            </Typography>
                                        </CardContent>
                                    </Card>
                                </Grid>
                            ))}
                        </Grid>
                    )}
                </Paper>
            </Container>
        </Box>
    );
}

export default Dashboard;