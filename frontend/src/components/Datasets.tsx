// frontend/src/components/Datasets.tsx - Complete working version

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
    Snackbar,
} from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import DeleteIcon from '@mui/icons-material/Delete';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import AccountCircleIcon from '@mui/icons-material/AccountCircle';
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
    const [uploading, setUploading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [openDialog, setOpenDialog] = useState(false);
    const [snackbar, setSnackbar] = useState<{
        open: boolean;
        message: string;
        severity: 'success' | 'error' | 'info' | 'warning';
    }>({
        open: false,
        message: '',
        severity: 'info',
    });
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
        setError(null);
    };

    const handleCloseDialog = () => {
        setOpenDialog(false);
        setFormData({ name: '', project: '', description: '', file: null });
        setError(null);
    };

    const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        if (event.target.files && event.target.files[0]) {
            const file = event.target.files[0];
            console.log('📁 File selected:', file.name, file.size, 'bytes');
            setFormData({ ...formData, file: file });
            setError(null);
        } else {
            console.log('⚠️ No file selected');
        }
    };

    const handleSubmit = async () => {
        console.log('🔍 Form data before submit:', {
            name: formData.name,
            project: formData.project,
            description: formData.description,
            file: formData.file ? formData.file.name : 'No file'
        });

        // Validate required fields
        if (!formData.name || formData.name.trim() === '') {
            setError('Please enter a dataset name');
            return;
        }

        if (!formData.project || formData.project === '') {
            setError('Please select a project');
            return;
        }

        if (!formData.file) {
            setError('Please select a file to upload');
            return;
        }

        try {
            setUploading(true);
            setError(null);
            
            // Create FormData - THIS IS THE IMPORTANT PART
            const data = new FormData();
            data.append('name', formData.name.trim());
            data.append('project', formData.project);
            data.append('description', formData.description || '');
            data.append('file', formData.file); // ← THIS MUST BE SENT
            data.append('rows', '0');
            data.append('columns', '0');

            console.log('📤 Sending upload request...');
            console.log('  Name:', formData.name);
            console.log('  Project:', formData.project);
            console.log('  File:', formData.file.name);
            console.log('  File size:', formData.file.size);
            console.log('  File type:', formData.file.type);

            // Log FormData contents
            for (let [key, value] of data.entries()) {
                if (value instanceof File) {
                    console.log(`  ${key}: ${value.name} (${value.size} bytes)`);
                } else {
                    console.log(`  ${key}: ${value}`);
                }
            }

            const response = await createDataset(data);
            console.log('✅ Upload response:', response.data);
            
            handleCloseDialog();
            fetchData();
            setSnackbar({
                open: true,
                message: '✅ Dataset uploaded successfully!',
                severity: 'success',
            });
        } catch (err: any) {
            console.error('❌ Upload error:', err);
            console.error('  Response:', err.response);
            console.error('  Data:', err.response?.data);
            
            const errorMsg = err.response?.data?.detail || err.response?.data?.message || err.message || 'Failed to upload dataset';
            setError(errorMsg);
            setSnackbar({
                open: true,
                message: `❌ Upload failed: ${errorMsg}`,
                severity: 'error',
            });
        } finally {
            setUploading(false);
        }
    };

    const handleDelete = async (id: number) => {
        if (window.confirm('Are you sure you want to delete this dataset?')) {
            try {
                await deleteDataset(id);
                fetchData();
                setSnackbar({
                    open: true,
                    message: '🗑️ Dataset deleted successfully',
                    severity: 'info',
                });
            } catch (err: any) {
                setError(err.message || 'Failed to delete dataset');
            }
        }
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
                        Datasets
                    </Typography>
                    <MuiIconButton
                        size="large"
                        onClick={handleMenu}
                        color="inherit"
                    >
                        <AccountCircleIcon />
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
                        {error && (
                            <Alert severity="error" sx={{ mb: 2, mt: 1 }}>
                                {error}
                            </Alert>
                        )}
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
                                {projects.length === 0 ? (
                                    <MenuItem disabled>No projects available</MenuItem>
                                ) : (
                                    projects.map((project) => (
                                        <MenuItem key={project.id} value={project.id}>
                                            {project.name}
                                        </MenuItem>
                                    ))
                                )}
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
                            startIcon={<CloudUploadIcon />}
                            fullWidth
                            sx={{ mt: 2 }}
                            disabled={uploading}
                        >
                            {uploading ? 'Uploading...' : 'Choose CSV File'}
                            <input
                                type="file"
                                hidden
                                accept=".csv"
                                onChange={handleFileChange}
                                disabled={uploading}
                            />
                        </Button>
                        {formData.file && (
                            <Typography variant="caption" sx={{ display: 'block', mt: 1 }}>
                                ✅ Selected: {formData.file.name} ({(formData.file.size / 1024).toFixed(2)} KB)
                            </Typography>
                        )}
                    </DialogContent>
                    <DialogActions>
                        <Button onClick={handleCloseDialog} disabled={uploading}>Cancel</Button>
                        <Button 
                            onClick={handleSubmit} 
                            variant="contained" 
                            disabled={uploading || !formData.name || !formData.project || !formData.file}
                            startIcon={uploading ? <CircularProgress size={20} /> : null}
                        >
                            {uploading ? 'Uploading...' : 'Upload'}
                        </Button>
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

export default Datasets;