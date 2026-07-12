import React, { useState, useEffect } from 'react';
import {
    Box,
    Container,
    Paper,
    Typography,
    Button,
    TextField,
    Select,
    MenuItem,
    FormControl,
    InputLabel,
    Alert,
    CircularProgress,
    Card,
    CardContent,
    Grid,
    AppBar,
    Toolbar,
    IconButton,
    Menu,
    MenuItem as MuiMenuItem,
} from '@mui/material';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import AccountCircleIcon from '@mui/icons-material/AccountCircle';
import ScienceIcon from '@mui/icons-material/Science';
import { useNavigate } from 'react-router-dom';
import { getModels, makePrediction, logout } from '../api/client';

interface Model {
    id: number;
    name: string;
    model_type: string;
    status: string;
}

function Predictions() {
    const navigate = useNavigate();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [models, setModels] = useState<Model[]>([]);
    const [loading, setLoading] = useState(true);
    const [predicting, setPredicting] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [prediction, setPrediction] = useState<any>(null);
    const [formData, setFormData] = useState({
        model_id: '',
        features: '',
    });

    useEffect(() => {
        fetchModels();
    }, []);

    const fetchModels = async () => {
        try {
            setLoading(true);
            const response = await getModels();
            const completedModels = (response.data.results || []).filter(
                (m: Model) => m.status === 'completed'
            );
            setModels(completedModels);
            setError(null);
        } catch (err: any) {
            setError(err.message || 'Failed to fetch models');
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

    const handleSubmit = async () => {
        if (!formData.model_id || !formData.features) {
            setError('Please select a model and enter features');
            return;
        }

        try {
            setPredicting(true);
            setError(null);
            const featuresArray = formData.features
                .split(',')
                .map(f => parseFloat(f.trim()))
                .filter(f => !isNaN(f));

            if (featuresArray.length === 0) {
                throw new Error('Please enter valid numeric features');
            }

            const response = await makePrediction(parseInt(formData.model_id), featuresArray);
            setPrediction(response.data);
        } catch (err: any) {
            setError(err.message || 'Failed to make prediction');
        } finally {
            setPredicting(false);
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
                    <IconButton color="inherit" onClick={() => navigate('/')}>
                        <ArrowBackIcon />
                    </IconButton>
                    <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
                        Predictions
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
                        <MuiMenuItem onClick={handleLogout}>Logout</MuiMenuItem>
                    </Menu>
                </Toolbar>
            </AppBar>

            <Container maxWidth="lg" sx={{ mt: 4, mb: 4 }}>
                {error && (
                    <Alert severity="error" sx={{ mb: 3 }}>
                        {error}
                    </Alert>
                )}

                <Grid container spacing={3}>
                    <Grid item xs={12} md={6}>
                        <Paper sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Make a Prediction
                            </Typography>
                            <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
                                Select a trained model and enter feature values to get a prediction.
                            </Typography>

                            <FormControl fullWidth sx={{ mb: 2 }} required>
                                <InputLabel>Model</InputLabel>
                                <Select
                                    value={formData.model_id}
                                    onChange={(e) => setFormData({ ...formData, model_id: e.target.value })}
                                    label="Model"
                                >
                                    {models.length === 0 ? (
                                        <MenuItem disabled>No trained models available</MenuItem>
                                    ) : (
                                        models.map((model) => (
                                            <MenuItem key={model.id} value={model.id}>
                                                {model.name} ({model.model_type})
                                            </MenuItem>
                                        ))
                                    )}
                                </Select>
                            </FormControl>

                            <TextField
                                fullWidth
                                multiline
                                rows={3}
                                label="Features (comma separated)"
                                placeholder="e.g., 35, 75000, 12, 3"
                                value={formData.features}
                                onChange={(e) => setFormData({ ...formData, features: e.target.value })}
                                sx={{ mb: 2 }}
                                helperText="Enter numeric values separated by commas"
                            />

                            <Button
                                variant="contained"
                                color="primary"
                                fullWidth
                                onClick={handleSubmit}
                                disabled={predicting || !formData.model_id || !formData.features}
                                startIcon={<ScienceIcon />}
                            >
                                {predicting ? <CircularProgress size={24} /> : 'Predict'}
                            </Button>
                        </Paper>
                    </Grid>

                    <Grid item xs={12} md={6}>
                        <Paper sx={{ p: 3 }}>
                            <Typography variant="h5" gutterBottom>
                                Prediction Result
                            </Typography>
                            {prediction ? (
                                <Card variant="outlined">
                                    <CardContent>
                                        <Typography variant="h6" color="primary" gutterBottom>
                                            Result
                                        </Typography>
                                        <Typography variant="body1" sx={{ wordBreak: 'break-all' }}>
                                            {JSON.stringify(prediction, null, 2)}
                                        </Typography>
                                        {prediction.prediction && (
                                            <Box sx={{ mt: 2, p: 2, bgcolor: 'success.light', borderRadius: 1 }}>
                                                <Typography variant="body2" color="success.dark">
                                                    Prediction: {prediction.prediction.join(', ')}
                                                </Typography>
                                            </Box>
                                        )}
                                    </CardContent>
                                </Card>
                            ) : (
                                <Typography color="text.secondary" sx={{ textAlign: 'center', py: 4 }}>
                                    Enter features and click "Predict" to see results
                                </Typography>
                            )}
                        </Paper>
                    </Grid>
                </Grid>
            </Container>
        </Box>
    );
}

export default Predictions;