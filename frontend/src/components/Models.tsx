import React, { useState, useEffect } from 'react';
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
    Avatar,
    LinearProgress,
} from '@mui/material';
import {
    Add as AddIcon,
    Delete as DeleteIcon,
    PlayArrow as TrainIcon,
    ArrowBack as ArrowBackIcon,
    AccountCircle,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { getModels, createModel, deleteModel, startTraining, getProjects, getDatasets, logout } from '../api/client';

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
}

interface Project {
    id: number;
    name: string;
}

interface Dataset {
    id: number;
    name: string;
    project: number;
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
    const [formData, setFormData] = useState({
        name: '',
        model_type: '',
        project: '',
        dataset: '',
        target_column: '',
        features: '',
    });

    useEffect(() => {
        fetchData();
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
    };

    const handleCloseDialog = () => {
        setOpenDialog(false);
    };

    const handleSubmit = async () => {
        try {
            const featuresArray = formData.features
                .split(',')
                .map(f => f.trim())
                .filter(f => f);

            await createModel({
                name: formData.name,
                model_type: formData.model_type,
                project: parseInt(formData.project),
                dataset: parseInt(formData.dataset),
                target_column: formData.target_column,
                features: featuresArray,
                status: 'pending',
            });
            handleCloseDialog();
            fetchData();
        } catch (err: any) {
            setError(err.message || 'Failed to create model');
        }
    };

    const handleDelete = async (id: number) => {
        if (window.confirm('Are you sure you want to delete this model?')) {
            try {
                await deleteModel(id);
                fetchData();
            } catch (err: any) {
                setError(err.message || 'Failed to delete model');
            }
        }
    };

    const handleTrain = async (id: number) => {
        try {
            await startTraining(id);
            fetchData();
        } catch (err: any) {
            setError(err.message || 'Failed to start training');
        }
    };

    const getStatusColor = (status: string) => {
        switch (status) {
            case 'completed': return 'success';
            case 'training': return 'warning';
            case 'failed': return 'error';
            default: return 'default';
        }
    };

    if (loading) {
        return (
            <Box display="flex" justifyContent="center" alignItems="center" minHeight="100vh">
                <CircularProgress />
            </Box>
        );
    }

    return (
        <Box sx={{ flexGrow: 1 }}>
            <AppBar position="static">
                <Toolbar>
                    <IconButton color="inherit" onClick={() => navigate('/')}>
                        <ArrowBackIcon />
                    </IconButton>
                    <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
                        Models
                    </Typography>
                    <IconButton
                        size="large"
                        onClick={handleMenu}
                        color="inherit"
                    >
                        <AccountCircle />
                    </IconButton>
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

                <Box display="flex" justifyContent="space-between" alignItems="center" sx={{ mb: 3 }}>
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
                                <TableCell>Created At</TableCell>
                                <TableCell>Actions</TableCell>
                            </TableRow>
                        </TableHead>
                        <TableBody>
                            {models.length === 0 ? (
                                <TableRow>
                                    <TableCell colSpan={7} align="center">
                                        <Typography color="text.secondary">
                                            No models found. Create your first model!
                                        </Typography>
                                    </TableCell>
                                </TableRow>
                            ) : (
                                models.map((model) => (
                                    <TableRow key={model.id}>
                                        <TableCell>{model.name}</TableCell>
                                        <TableCell>{model.model_type}</TableCell>
                                        <TableCell>{model.project_name}</TableCell>
                                        <TableCell>
                                            <Chip
                                                label={model.status}
                                                color={getStatusColor(model.status)}
                                                size="small"
                                            />
                                        </TableCell>
                                        <TableCell>
                                            {model.accuracy ? `${(model.accuracy * 100).toFixed(2)}%` : '-'}
                                        </TableCell>
                                        <TableCell>
                                            {new Date(model.created_at).toLocaleDateString()}
                                        </TableCell>
                                        <TableCell>
                                            <IconButton
                                                size="small"
                                                color="primary"
                                                onClick={() => handleTrain(model.id)}
                                                disabled={model.status === 'training'}
                                            >
                                                <TrainIcon />
                                            </IconButton>
                                            <IconButton
                                                size="small"
                                                color="error"
                                                onClick={() => handleDelete(model.id)}
                                            >
                                                <DeleteIcon />
                                            </IconButton>
                                        </TableCell>
                                    </TableRow>
                                ))
                            )}
                        </TableBody>
                    </Table>
                </TableContainer>

                <Dialog open={openDialog} onClose={handleCloseDialog} maxWidth="sm" fullWidth>
                    <DialogTitle>Create New Model</DialogTitle>
                    <DialogContent>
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
                                {datasets.map((dataset) => (
                                    <MenuItem key={dataset.id} value={dataset.id}>
                                        {dataset.name}
                                    </MenuItem>
                                ))}
                            </Select>
                        </FormControl>
                        <TextField
                            margin="dense"
                            label="Target Column"
                            fullWidth
                            required
                            value={formData.target_column}
                            onChange={(e) => setFormData({ ...formData, target_column: e.target.value })}
                        />
                        <TextField
                            margin="dense"
                            label="Features (comma separated)"
                            fullWidth
                            helperText="e.g., age, income, usage_frequency"
                            value={formData.features}
                            onChange={(e) => setFormData({ ...formData, features: e.target.value })}
                        />
                    </DialogContent>
                    <DialogActions>
                        <Button onClick={handleCloseDialog}>Cancel</Button>
                        <Button onClick={handleSubmit} variant="contained">
                            Create
                        </Button>
                    </DialogActions>
                </Dialog>
            </Container>
        </Box>
    );
}

export default Models;