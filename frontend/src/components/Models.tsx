// frontend/src/components/Models.tsx
import React, { useState, useEffect } from 'react';
import CloseIcon from '@mui/icons-material/Close';
import TableChartIcon from '@mui/icons-material/TableChart';
import AssessmentIcon from '@mui/icons-material/Assessment';
import BarChartIcon from '@mui/icons-material/BarChart';
import {
    Box,
    Container,
    Paper,
    Typography,
    Button,
    Table,
    TableBody,
    TableCell,
    TableContainer,
    TableHead,
    TableRow,
    Dialog,
    DialogTitle,
    DialogContent,
    DialogActions,
    TextField,
    Select,
    MenuItem,
    FormControl,
    InputLabel,
    Chip,
    IconButton,
    Alert,
    CircularProgress,
    AppBar,
    Toolbar,
    IconButton as MuiIconButton,
    Menu,
    MenuItem as MuiMenuItem,
    Tooltip,
    Snackbar,
    LinearProgress,
    Card,
    CardContent,
    Grid,
    Divider,
} from '@mui/material';
import {
    Add as AddIcon,
    Delete as DeleteIcon,
    PlayArrow as TrainIcon,
    ArrowBack as ArrowBackIcon,
    AccountCircle,
    AutoAwesome as AutoAwesomeIcon,
    CheckCircle as CheckCircleIcon,
    Error as ErrorIcon,
    Pending as PendingIcon,
    GetApp as ExportIcon,
    Info as InfoIcon,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { 
    getModels, 
    createModel, 
    deleteModel, 
    startTraining, 
    startAIPipeline,
    getAIPipelineStatus,
    getProjects, 
    getDatasets, 
    logout,
    downloadCSVResults,
    downloadMetricsCSV,
    downloadImportanceCSV
} from '../api/client';

interface Model {
    id: number;
    name: string;
    model_type: string;
    project: number;
    project_name: string;
    dataset: number;
    dataset_name: string;
    target_column: string;
    features: string[];
    status: string;
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    created_at: string;
    created_by: string;
    file_path: string;
    training_time: number;
    metrics: any;
}

interface Project {
    id: number;
    name: string;
}

interface Dataset {
    id: number;
    name: string;
    project: number;
    project_name: string;
}

function Models() {
    const navigate = useNavigate();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [models, setModels] = useState<Model[]>([]);
    const [projects, setProjects] = useState<Project[]>([]);
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [openDialog, setOpenDialog] = useState(false);
    const [selectedModel, setSelectedModel] = useState<Model | null>(null);
    const [openDetailsDialog, setOpenDetailsDialog] = useState(false);
    const [formData, setFormData] = useState({
        name: '',
        model_type: '',
        project: '',
        dataset: '',
        target_column: '',
        features: '',
    });
    const [aiStatus, setAiStatus] = useState<{ [key: number]: string }>({});
    const [aiProgress, setAiProgress] = useState<{ [key: number]: number }>({});
    const [snackbar, setSnackbar] = useState<{
        open: boolean;
        message: string;
        severity: 'success' | 'error' | 'info' | 'warning';
    }>({
        open: false,
        message: '',
        severity: 'info',
    });

    useEffect(() => {
        fetchData();
        const interval = setInterval(checkAIPipelineStatus, 5000);
        return () => clearInterval(interval);
    }, []);

    const fetchData = async () => {
        try {
            setLoading(true);
            const [modelsRes, projectsRes, datasetsRes] = await Promise.all([
                getModels(),
                getProjects(),
                getDatasets(),
            ]);
            setModels(modelsRes.data.results || []);
            setProjects(projectsRes.data.results || []);
            setDatasets(datasetsRes.data.results || []);
            setError(null);
        } catch (err: any) {
            setError(err.message || 'Failed to fetch data');
        } finally {
            setLoading(false);
        }
    };

    const checkAIPipelineStatus = async () => {
        const aiModels = models.filter(m => 
            aiStatus[m.id] === 'running' || aiStatus[m.id] === 'pending'
        );
        
        for (const model of aiModels) {
            try {
                const response = await getAIPipelineStatus(model.id.toString());
                if (response.data.status === 'completed') {
                    setAiStatus(prev => ({ ...prev, [model.id]: 'completed' }));
                    setAiProgress(prev => ({ ...prev, [model.id]: 100 }));
                    setSnackbar({
                        open: true,
                        message: `🤖 AI Pipeline completed for ${model.name}!`,
                        severity: 'success',
                    });
                    fetchData();
                } else if (response.data.status === 'failed') {
                    setAiStatus(prev => ({ ...prev, [model.id]: 'failed' }));
                    setAiProgress(prev => ({ ...prev, [model.id]: 0 }));
                    setSnackbar({
                        open: true,
                        message: `❌ AI Pipeline failed for ${model.name}`,
                        severity: 'error',
                    });
                } else {
                    setAiProgress(prev => ({ 
                        ...prev, 
                        [model.id]: Math.min((prev[model.id] || 0) + 5, 90) 
                    }));
                }
            } catch (err) {
                console.error('Error checking AI status:', err);
            }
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

    const handleOpenDialog = () => {
        setOpenDialog(true);
        setFormData({
            name: '',
            model_type: '',
            project: '',
            dataset: '',
            target_column: '',
            features: '',
        });
        setError(null);
    };

    const handleCloseDialog = () => {
        setOpenDialog(false);
        setFormData({
            name: '',
            model_type: '',
            project: '',
            dataset: '',
            target_column: '',
            features: '',
        });
        setError(null);
    };

    const handleSubmit = async () => {
        try {
            // Validate form
            if (!formData.name || !formData.model_type || !formData.project || !formData.dataset) {
                setError('Please fill in all required fields');
                return;
            }

            const featuresArray = formData.features
                .split(',')
                .map(f => f.trim())
                .filter(f => f);

            if (featuresArray.length === 0) {
                setError('Please enter at least one feature');
                return;
            }

            // Check if target column is in features (prevent data leakage)
            if (featuresArray.includes(formData.target_column)) {
                setError(`⚠️ Cannot include target column '${formData.target_column}' in features`);
                return;
            }

            const payload = {
                name: formData.name,
                model_type: formData.model_type,
                project: parseInt(formData.project),
                dataset: parseInt(formData.dataset),
                target_column: formData.target_column,
                features: featuresArray,
                status: 'pending',
            };

            console.log('📤 Creating model with payload:', payload);
            await createModel(payload);
            
            handleCloseDialog();
            setSnackbar({
                open: true,
                message: '✅ Model created successfully!',
                severity: 'success',
            });
            fetchData();
        } catch (err: any) {
            console.error('❌ Failed to create model:', err.response?.data || err.message);
            const errorMsg = err.response?.data?.detail || err.message || 'Failed to create model';
            setError(errorMsg);
            setSnackbar({
                open: true,
                message: `❌ ${errorMsg}`,
                severity: 'error',
            });
        }
    };

    const handleDelete = async (id: number) => {
        if (window.confirm('Are you sure you want to delete this model?')) {
            try {
                await deleteModel(id);
                setSnackbar({
                    open: true,
                    message: '🗑️ Model deleted successfully',
                    severity: 'info',
                });
                fetchData();
            } catch (err: any) {
                setError(err.message || 'Failed to delete model');
            }
        }
    };

    const handleTrain = async (id: number) => {
        try {
            setSnackbar({
                open: true,
                message: '🚀 Training started! This may take a few seconds...',
                severity: 'info',
            });
            await startTraining(id);
            fetchData();
        } catch (err: any) {
            const errorMsg = err.response?.data?.error || err.message || 'Failed to start training';
            setError(errorMsg);
            setSnackbar({
                open: true,
                message: `❌ ${errorMsg}`,
                severity: 'error',
            });
        }
    };

    const handleAIPipeline = async (id: number) => {
        try {
            setAiStatus(prev => ({ ...prev, [id]: 'pending' }));
            const response = await startAIPipeline(id);
            setAiStatus(prev => ({ ...prev, [id]: 'running' }));
            setAiProgress(prev => ({ ...prev, [id]: 10 }));
            setSnackbar({
                open: true,
                message: '🤖 AI Pipeline started! AI is analyzing your data...',
                severity: 'info',
            });
            fetchData();
        } catch (err: any) {
            setAiStatus(prev => ({ ...prev, [id]: 'failed' }));
            const errorMsg = err.response?.data?.error || err.message || 'Failed to start AI pipeline';
            setError(errorMsg);
            setSnackbar({
                open: true,
                message: `❌ ${errorMsg}`,
                severity: 'error',
            });
        }
    };

    // ============ EXPORT FUNCTIONS ============

    const handleExport = async (model: Model) => {
        try {
            if (!model.file_path) {
                setError('Model file not found');
                return;
            }
            
            const response = await fetch(`/api/models/${model.id}/download/`, {
                headers: {
                    'Authorization': `Bearer ${localStorage.getItem('access_token')}`,
                },
            });
            
            if (!response.ok) {
                throw new Error('Failed to download model');
            }
            
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${model.name}.pkl`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
            
            setSnackbar({
                open: true,
                message: '✅ Model exported successfully!',
                severity: 'success',
            });
        } catch (err: any) {
            setError(err.message || 'Failed to export model');
            setSnackbar({
                open: true,
                message: `❌ Export failed: ${err.message}`,
                severity: 'error',
            });
        }
    };

    const handleDownloadCSV = async (model: Model) => {
        try {
            setSnackbar({
                open: true,
                message: '📊 Generating predictions CSV...',
                severity: 'info',
            });
            const blob = await downloadCSVResults(model.id);
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `model_${model.id}_predictions.csv`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
            setSnackbar({
                open: true,
                message: '✅ Predictions CSV downloaded!',
                severity: 'success',
            });
        } catch (err: any) {
            console.error('❌ CSV download error:', err);
            setSnackbar({
                open: true,
                message: `❌ Failed to download CSV: ${err.message}`,
                severity: 'error',
            });
        }
    };

    const handleDownloadMetrics = async (model: Model) => {
        try {
            setSnackbar({
                open: true,
                message: '📊 Downloading metrics CSV...',
                severity: 'info',
            });
            const blob = await downloadMetricsCSV(model.id);
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `model_${model.id}_metrics.csv`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
            setSnackbar({
                open: true,
                message: '✅ Metrics CSV downloaded!',
                severity: 'success',
            });
        } catch (err: any) {
            console.error('❌ Metrics download error:', err);
            setSnackbar({
                open: true,
                message: `❌ Failed to download metrics: ${err.message}`,
                severity: 'error',
            });
        }
    };

    const handleDownloadImportance = async (model: Model) => {
        try {
            setSnackbar({
                open: true,
                message: '📊 Downloading feature importance CSV...',
                severity: 'info',
            });
            const blob = await downloadImportanceCSV(model.id);
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `model_${model.id}_importance.csv`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            document.body.removeChild(a);
            setSnackbar({
                open: true,
                message: '✅ Feature Importance CSV downloaded!',
                severity: 'success',
            });
        } catch (err: any) {
            console.error('❌ Importance download error:', err);
            setSnackbar({
                open: true,
                message: `❌ Failed to download importance: ${err.message}`,
                severity: 'error',
            });
        }
    };

    const handleViewDetails = (model: Model) => {
        setSelectedModel(model);
        setOpenDetailsDialog(true);
    };

    const getStatusColor = (status: string) => {
        switch (status) {
            case 'completed': return 'success';
            case 'training': return 'warning';
            case 'failed': return 'error';
            default: return 'default';
        }
    };

    const getStatusIcon = (status: string) => {
        switch (status) {
            case 'completed': return <CheckCircleIcon sx={{ fontSize: 16 }} />;
            case 'training': return <CircularProgress size={16} />;
            case 'failed': return <ErrorIcon sx={{ fontSize: 16 }} />;
            default: return <PendingIcon sx={{ fontSize: 16 }} />;
        }
    };

    const formatMetric = (value: number | null | undefined) => {
        if (value === null || value === undefined) return '-';
        return (value * 100).toFixed(2) + '%';
    };

    if (loading) {
        return (
            <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: '100vh' }}>
                <CircularProgress />
            </Box>
        );
    }

    return (
        <Box sx={{ flexGrow: 1 }}>
            <AppBar position="static">
                <Toolbar>
                    <MuiIconButton color="inherit" onClick={() => navigate('/')}>
                        <ArrowBackIcon />
                    </MuiIconButton>
                    <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
                        Models
                    </Typography>
                    <MuiIconButton
                        size="large"
                        onClick={handleMenu}
                        color="inherit"
                    >
                        <AccountCircle />
                    </MuiIconButton>
                    <Menu
                        anchorEl={anchorEl}
                        open={Boolean(anchorEl)}
                        onClose={handleClose}
                    >
                        <MuiMenuItem onClick={handleLogout}>Logout</MuiMenuItem>
                    </Menu>
                </Toolbar>
            </AppBar>

            <Container maxWidth="lg" sx={{ mt: 4, mb: 4 }}>
                {error && (
                    <Alert severity="error" sx={{ mb: 3 }} action={
                        <Button color="inherit" size="small" onClick={fetchData}>
                            Retry
                        </Button>
                    }>
                        {error}
                    </Alert>
                )}

                <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
                    <Typography variant="h4">Models</Typography>
                    <Button
                        variant="contained"
                        startIcon={<AddIcon />}
                        onClick={handleOpenDialog}
                    >
                        Create Model
                    </Button>
                </Box>

                <TableContainer component={Paper}>
                    <Table>
                        <TableHead>
                            <TableRow>
                                <TableCell>Name</TableCell>
                                <TableCell>Type</TableCell>
                                <TableCell>Project</TableCell>
                                <TableCell>Status</TableCell>
                                <TableCell>Accuracy</TableCell>
                                <TableCell>Precision</TableCell>
                                <TableCell>Recall</TableCell>
                                <TableCell>F1 Score</TableCell>
                                <TableCell>Created At</TableCell>
                                <TableCell>Actions</TableCell>
                            </TableRow>
                        </TableHead>
                        <TableBody>
                            {models.length === 0 ? (
                                <TableRow>
                                    <TableCell colSpan={10} align="center">
                                        <Typography color="text.secondary">
                                            No models found. Create your first model!
                                        </Typography>
                                    </TableCell>
                                </TableRow>
                            ) : (
                                models.map((model) => (
                                    <TableRow key={model.id}>
                                        <TableCell>{model.name}</TableCell>
                                        <TableCell>
                                            <Chip 
                                                label={model.model_type} 
                                                size="small" 
                                                color={model.model_type === 'classification' ? 'primary' : 'secondary'}
                                            />
                                        </TableCell>
                                        <TableCell>{model.project_name}</TableCell>
                                        <TableCell>
                                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                                                {getStatusIcon(model.status)}
                                                <Chip
                                                    label={model.status}
                                                    color={getStatusColor(model.status)}
                                                    size="small"
                                                />
                                            </Box>
                                            {aiStatus[model.id] === 'running' && (
                                                <Box sx={{ mt: 1, width: '100%' }}>
                                                    <LinearProgress 
                                                        variant="determinate" 
                                                        value={aiProgress[model.id] || 0} 
                                                        sx={{ height: 4, borderRadius: 2 }}
                                                    />
                                                    <Typography variant="caption" color="text.secondary">
                                                        AI analyzing: {aiProgress[model.id] || 0}%
                                                    </Typography>
                                                </Box>
                                            )}
                                        </TableCell>
                                        <TableCell>
                                            {model.status === 'completed' ? formatMetric(model.accuracy) : '-'}
                                        </TableCell>
                                        <TableCell>
                                            {model.status === 'completed' && model.model_type === 'classification' ? formatMetric(model.precision) : '-'}
                                        </TableCell>
                                        <TableCell>
                                            {model.status === 'completed' && model.model_type === 'classification' ? formatMetric(model.recall) : '-'}
                                        </TableCell>
                                        <TableCell>
                                            {model.status === 'completed' && model.model_type === 'classification' ? formatMetric(model.f1_score) : '-'}
                                        </TableCell>
                                        <TableCell>
                                            {new Date(model.created_at).toLocaleDateString()}
                                        </TableCell>
                                        <TableCell>
                                            <Tooltip title="View model details">
                                                <IconButton
                                                    size="small"
                                                    color="info"
                                                    onClick={() => handleViewDetails(model)}
                                                >
                                                    <InfoIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Train model">
                                                <IconButton
                                                    size="small"
                                                    color="primary"
                                                    onClick={() => handleTrain(model.id)}
                                                    disabled={model.status === 'training' || model.status === 'completed'}
                                                >
                                                    <TrainIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="🤖 AutoML - Let AI do everything">
                                                <IconButton
                                                    size="small"
                                                    color="secondary"
                                                    onClick={() => handleAIPipeline(model.id)}
                                                    disabled={model.status === 'training' || model.status === 'completed'}
                                                >
                                                    <AutoAwesomeIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Export model as .pkl">
                                                <IconButton
                                                    size="small"
                                                    color="success"
                                                    onClick={() => handleExport(model)}
                                                    disabled={model.status !== 'completed' || !model.file_path}
                                                >
                                                    <ExportIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Download Predictions CSV">
                                                <IconButton
                                                    size="small"
                                                    color="primary"
                                                    onClick={() => handleDownloadCSV(model)}
                                                    disabled={model.status !== 'completed'}
                                                >
                                                    <TableChartIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Download Metrics CSV">
                                                <IconButton
                                                    size="small"
                                                    color="info"
                                                    onClick={() => handleDownloadMetrics(model)}
                                                    disabled={model.status !== 'completed'}
                                                >
                                                    <AssessmentIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Download Feature Importance CSV">
                                                <IconButton
                                                    size="small"
                                                    color="warning"
                                                    onClick={() => handleDownloadImportance(model)}
                                                    disabled={model.status !== 'completed'}
                                                >
                                                    <BarChartIcon />
                                                </IconButton>
                                            </Tooltip>
                                            <Tooltip title="Delete model">
                                                <IconButton
                                                    size="small"
                                                    color="error"
                                                    onClick={() => handleDelete(model.id)}
                                                >
                                                    <DeleteIcon />
                                                </IconButton>
                                            </Tooltip>
                                        </TableCell>
                                    </TableRow>
                                ))
                            )}
                        </TableBody>
                    </Table>
                </TableContainer>

                {/* Create Model Dialog */}
                <Dialog open={openDialog} onClose={handleCloseDialog} maxWidth="sm" fullWidth>
                    <DialogTitle>Create New Model</DialogTitle>
                    <DialogContent>
                        {error && (
                            <Alert severity="error" sx={{ mb: 2, mt: 1 }}>
                                {error}
                            </Alert>
                        )}
                        <TextField
                            autoFocus
                            margin="dense"
                            label="Model Name"
                            fullWidth
                            required
                            value={formData.name}
                            onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                        />
                        <FormControl fullWidth margin="dense" required>
                            <InputLabel>Model Type</InputLabel>
                            <Select
                                value={formData.model_type}
                                onChange={(e) => setFormData({ ...formData, model_type: e.target.value })}
                                label="Model Type"
                            >
                                <MenuItem value="classification">Classification</MenuItem>
                                <MenuItem value="regression">Regression</MenuItem>
                                <MenuItem value="clustering">Clustering</MenuItem>
                            </Select>
                        </FormControl>
                        <FormControl fullWidth margin="dense" required>
                            <InputLabel>Project</InputLabel>
                            <Select
                                value={formData.project}
                                onChange={(e) => setFormData({ ...formData, project: e.target.value })}
                                label="Project"
                            >
                                {projects.map((project) => (
                                    <MenuItem key={project.id} value={project.id}>
                                        {project.name}
                                    </MenuItem>
                                ))}
                            </Select>
                        </FormControl>
                        <FormControl fullWidth margin="dense" required>
                            <InputLabel>Dataset</InputLabel>
                            <Select
                                value={formData.dataset}
                                onChange={(e) => setFormData({ ...formData, dataset: e.target.value })}
                                label="Dataset"
                            >
                                {datasets.length === 0 ? (
                                    <MenuItem disabled>No datasets available - Upload one first!</MenuItem>
                                ) : (
                                    datasets.map((dataset) => (
                                        <MenuItem key={dataset.id} value={dataset.id}>
                                            {dataset.name} (Project: {dataset.project_name})
                                        </MenuItem>
                                    ))
                                )}
                            </Select>
                        </FormControl>
                        <TextField
                            margin="dense"
                            label="Target Column"
                            fullWidth
                            required
                            value={formData.target_column}
                            onChange={(e) => setFormData({ ...formData, target_column: e.target.value })}
                            helperText="The column you want to predict"
                        />
                        <TextField
                            margin="dense"
                            label="Features (comma separated)"
                            fullWidth
                            helperText="e.g., age, income, usage_frequency (DO NOT include target column)"
                            value={formData.features}
                            onChange={(e) => setFormData({ ...formData, features: e.target.value })}
                        />
                    </DialogContent>
                    <DialogActions>
                        <Button onClick={handleCloseDialog}>Cancel</Button>
                        <Button 
                            onClick={handleSubmit} 
                            variant="contained"
                            disabled={!formData.name || !formData.model_type || !formData.project || !formData.dataset}
                        >
                            Create
                        </Button>
                    </DialogActions>
                </Dialog>

                {/* Model Details Dialog */}
                <Dialog open={openDetailsDialog} onClose={() => setOpenDetailsDialog(false)} maxWidth="md" fullWidth>
                    <DialogTitle>
                        Model Details: {selectedModel?.name}
                        <IconButton 
                            sx={{ position: 'absolute', right: 8, top: 8 }}
                            onClick={() => setOpenDetailsDialog(false)}
                        >
                            <CloseIcon />
                        </IconButton>
                    </DialogTitle>
                    <DialogContent>
                        {selectedModel && (
                            <Box sx={{ mt: 2 }}>
                                <Grid container spacing={2}>
                                    <Grid item xs={12} md={6}>
                                        <Card variant="outlined">
                                            <CardContent>
                                                <Typography variant="subtitle2" color="text.secondary">Model Info</Typography>
                                                <Divider sx={{ my: 1 }} />
                                                <Typography><strong>Name:</strong> {selectedModel.name}</Typography>
                                                <Typography><strong>Type:</strong> {selectedModel.model_type}</Typography>
                                                <Typography><strong>Status:</strong> {selectedModel.status}</Typography>
                                                <Typography><strong>Project:</strong> {selectedModel.project_name}</Typography>
                                                <Typography><strong>Dataset:</strong> {selectedModel.dataset_name}</Typography>
                                                <Typography><strong>Target:</strong> {selectedModel.target_column}</Typography>
                                                <Typography><strong>Features:</strong> {selectedModel.features?.join(', ')}</Typography>
                                                <Typography><strong>Created:</strong> {new Date(selectedModel.created_at).toLocaleString()}</Typography>
                                                {selectedModel.training_time && (
                                                    <Typography><strong>Training Time:</strong> {selectedModel.training_time.toFixed(2)}s</Typography>
                                                )}
                                            </CardContent>
                                        </Card>
                                    </Grid>
                                    <Grid item xs={12} md={6}>
                                        <Card variant="outlined">
                                            <CardContent>
                                                <Typography variant="subtitle2" color="text.secondary">Performance Metrics</Typography>
                                                <Divider sx={{ my: 1 }} />
                                                {selectedModel.status === 'completed' ? (
                                                    <>
                                                        <Typography><strong>Accuracy:</strong> {formatMetric(selectedModel.accuracy)}</Typography>
                                                        {selectedModel.model_type === 'classification' && (
                                                            <>
                                                                <Typography><strong>Precision:</strong> {formatMetric(selectedModel.precision)}</Typography>
                                                                <Typography><strong>Recall:</strong> {formatMetric(selectedModel.recall)}</Typography>
                                                                <Typography><strong>F1 Score:</strong> {formatMetric(selectedModel.f1_score)}</Typography>
                                                            </>
                                                        )}
                                                        <Typography><strong>File:</strong> {selectedModel.file_path}</Typography>
                                                    </>
                                                ) : (
                                                    <Typography color="text.secondary">Model not yet trained</Typography>
                                                )}
                                            </CardContent>
                                        </Card>
                                    </Grid>
                                    {selectedModel.metrics?.feature_importance && (
                                        <Grid item xs={12}>
                                            <Card variant="outlined">
                                                <CardContent>
                                                    <Typography variant="subtitle2" color="text.secondary">Feature Importance</Typography>
                                                    <Divider sx={{ my: 1 }} />
                                                    {selectedModel.metrics.feature_importance.map((item: any) => (
                                                        <Box key={item.feature} sx={{ mb: 1 }}>
                                                            <Typography variant="body2">
                                                                {item.feature}: {(item.importance * 100).toFixed(2)}%
                                                            </Typography>
                                                            <LinearProgress 
                                                                variant="determinate" 
                                                                value={item.importance * 100} 
                                                                sx={{ height: 6, borderRadius: 3 }}
                                                            />
                                                        </Box>
                                                    ))}
                                                </CardContent>
                                            </Card>
                                        </Grid>
                                    )}
                                </Grid>
                            </Box>
                        )}
                    </DialogContent>
                    <DialogActions>
                        <Button onClick={() => setOpenDetailsDialog(false)}>Close</Button>
                    </DialogActions>
                </Dialog>
            </Container>

            <Snackbar
                open={snackbar.open}
                autoHideDuration={6000}
                onClose={() => setSnackbar(prev => ({ ...prev, open: false }))}
                anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
            >
                <Alert 
                    onClose={() => setSnackbar(prev => ({ ...prev, open: false }))} 
                    severity={snackbar.severity}
                    variant="filled"
                    sx={{ width: '100%' }}
                >
                    {snackbar.message}
                </Alert>
            </Snackbar>
        </Box>
    );
}

export default Models;