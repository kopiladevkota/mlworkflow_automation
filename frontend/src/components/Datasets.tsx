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
    IconButton,
    Alert,
    CircularProgress,
    AppBar,
    Toolbar,
    IconButton as MuiIconButton,
    Menu,
    MenuItem as MuiMenuItem,
    Avatar,
} from '@mui/material';
import {
    Add as AddIcon,
    Delete as DeleteIcon,
    CloudUpload as UploadIcon,
    ArrowBack as ArrowBackIcon,
    AccountCircle,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { getDatasets, createDataset, deleteDataset, getProjects, logout } from '../api/client';

interface Dataset {
    id: number;
    name: string;
    project: number;
    project_name: string;
    rows: number;
    columns: number;
    description: string;
    uploaded_at: string;
    uploaded_by: string;
}

interface Project {
    id: number;
    name: string;
}

function Datasets() {
    const navigate = useNavigate();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [datasets, setDatasets] = useState<Dataset[]>([]);
    const [projects, setProjects] = useState<Project[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [openDialog, setOpenDialog] = useState(false);
    const [formData, setFormData] = useState({
        name: '',
        project: '',
        description: '',
        file: null as File | null,
    });

    useEffect(() => {
        fetchData();
    }, []);

    const fetchData = async () => {
        try {
            setLoading(true);
            const [datasetsRes, projectsRes] = await Promise.all([
                getDatasets(),
                getProjects(),
            ]);
            setDatasets(datasetsRes.data.results || []);
            setProjects(projectsRes.data.results || []);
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
        setFormData({ name: '', project: '', description: '', file: null });
    };

    const handleCloseDialog = () => {
        setOpenDialog(false);
        setFormData({ name: '', project: '', description: '', file: null });
    };

    const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        if (event.target.files && event.target.files[0]) {
            setFormData({ ...formData, file: event.target.files[0] });
        }
    };

    const handleSubmit = async () => {
        if (!formData.name || !formData.project || !formData.file) {
            setError('Please fill in all required fields');
            return;
        }

        try {
            const data = new FormData();
            data.append('name', formData.name);
            data.append('project', formData.project);
            data.append('description', formData.description || '');
            data.append('file', formData.file);

            await createDataset(data);
            handleCloseDialog();
            fetchData();
        } catch (err: any) {
            setError(err.message || 'Failed to upload dataset');
        }
    };

    const handleDelete = async (id: number) => {
        if (window.confirm('Are you sure you want to delete this dataset?')) {
            try {
                await deleteDataset(id);
                fetchData();
            } catch (err: any) {
                setError(err.message || 'Failed to delete dataset');
            }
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
                        Datasets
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
                    <Typography variant="h4">Datasets</Typography>
                    <Button
                        variant="contained"
                        startIcon={<AddIcon />}
                        onClick={handleOpenDialog}
                    >
                        Upload Dataset
                    </Button>
                </Box>

                <TableContainer component={Paper}>
                    <Table>
                        <TableHead>
                            <TableRow>
                                <TableCell>Name</TableCell>
                                <TableCell>Project</TableCell>
                                <TableCell>Rows</TableCell>
                                <TableCell>Columns</TableCell>
                                <TableCell>Uploaded By</TableCell>
                                <TableCell>Uploaded At</TableCell>
                                <TableCell>Actions</TableCell>
                            </TableRow>
                        </TableHead>
                        <TableBody>
                            {datasets.length === 0 ? (
                                <TableRow>
                                    <TableCell colSpan={7} align="center">
                                        <Typography color="text.secondary">
                                            No datasets found. Upload your first dataset!
                                        </Typography>
                                    </TableCell>
                                </TableRow>
                            ) : (
                                datasets.map((dataset) => (
                                    <TableRow key={dataset.id}>
                                        <TableCell>{dataset.name}</TableCell>
                                        <TableCell>{dataset.project_name}</TableCell>
                                        <TableCell>{dataset.rows}</TableCell>
                                        <TableCell>{dataset.columns}</TableCell>
                                        <TableCell>{dataset.uploaded_by}</TableCell>
                                        <TableCell>
                                            {new Date(dataset.uploaded_at).toLocaleDateString()}
                                        </TableCell>
                                        <TableCell>
                                            <IconButton
                                                size="small"
                                                color="error"
                                                onClick={() => handleDelete(dataset.id)}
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
                    <DialogTitle>Upload Dataset</DialogTitle>
                    <DialogContent>
                        <TextField
                            autoFocus
                            margin="dense"
                            label="Dataset Name"
                            fullWidth
                            required
                            value={formData.name}
                            onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                        />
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
                        <TextField
                            margin="dense"
                            label="Description"
                            fullWidth
                            multiline
                            rows={2}
                            value={formData.description}
                            onChange={(e) => setFormData({ ...formData, description: e.target.value })}
                        />
                        <Button
                            variant="outlined"
                            component="label"
                            startIcon={<UploadIcon />}
                            fullWidth
                            sx={{ mt: 2 }}
                        >
                            Choose File
                            <input
                                type="file"
                                hidden
                                accept=".csv,.xlsx,.xls,.json"
                                onChange={handleFileChange}
                            />
                        </Button>
                        {formData.file && (
                            <Typography variant="caption" display="block" sx={{ mt: 1 }}>
                                Selected: {formData.file.name}
                            </Typography>
                        )}
                    </DialogContent>
                    <DialogActions>
                        <Button onClick={handleCloseDialog}>Cancel</Button>
                        <Button onClick={handleSubmit} variant="contained">
                            Upload
                        </Button>
                    </DialogActions>
                </Dialog>
            </Container>
        </Box>
    );
}

export default Datasets;