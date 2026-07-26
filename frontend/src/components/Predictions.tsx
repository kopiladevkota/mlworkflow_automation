// frontend/src/components/Predictions.tsx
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
    Chip,
    Divider,
    LinearProgress,
    Tooltip,
} from '@mui/material';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import AccountCircleIcon from '@mui/icons-material/AccountCircle';
import ScienceIcon from '@mui/icons-material/Science';
import ShuffleIcon from '@mui/icons-material/Shuffle';
import { useNavigate } from 'react-router-dom';
import { getModels, makePrediction, logout } from '../api/client';

interface Model {
    id: number;
    name: string;
    model_type: string;
    status: string;
    features: string[];
    target_column: string;
}

// Feature type detection
const getFeatureType = (featureName: string): 'numeric' | 'categorical' => {
    const categoricalKeywords = ['sex', 'gender', 'region', 'country', 'city', 'state', 'job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome', 'smoker'];
    const lowerName = featureName.toLowerCase();
    for (const keyword of categoricalKeywords) {
        if (lowerName.includes(keyword) || lowerName === keyword) {
            return 'categorical';
        }
    }
    return 'numeric';
};

// Encode categorical values to numbers
const encodeCategoricalFeature = (featureName: string, value: string): number => {
    const lowerFeature = featureName.toLowerCase();
    const lowerValue = value.toLowerCase().trim();
    
    // Sex/Gender
    if (lowerFeature.includes('sex') || lowerFeature === 'gender') {
        if (['male', 'm'].includes(lowerValue)) return 1;
        if (['female', 'f'].includes(lowerValue)) return 0;
        return 0;
    }
    
    // Yes/No
    if (['default', 'housing', 'loan', 'smoker'].some(k => lowerFeature.includes(k))) {
        if (['yes', 'y'].includes(lowerValue)) return 1;
        if (['no', 'n'].includes(lowerValue)) return 0;
        return 0;
    }
    
    // Region
    if (lowerFeature.includes('region')) {
        const map: { [key: string]: number } = {
            'north': 0, 'south': 1, 'east': 2, 'west': 3,
            'northeast': 0, 'southeast': 1, 'northwest': 2, 'southwest': 3
        };
        return map[lowerValue] ?? 0;
    }
    
    // Job
    if (lowerFeature.includes('job')) {
        const map: { [key: string]: number } = {
            'management': 0, 'technician': 1, 'entrepreneur': 2,
            'blue-collar': 3, 'admin': 4, 'services': 5,
            'retired': 6, 'student': 7, 'self-employed': 8, 'unknown': 9
        };
        return map[lowerValue] ?? 0;
    }
    
    // Marital
    if (lowerFeature.includes('marital')) {
        const map: { [key: string]: number } = {
            'married': 0, 'single': 1, 'divorced': 2, 'widowed': 3
        };
        return map[lowerValue] ?? 0;
    }
    
    // Education
    if (lowerFeature.includes('education')) {
        const map: { [key: string]: number } = {
            'primary': 0, 'secondary': 1, 'tertiary': 2,
            'unknown': 3, 'high school': 0, 'bachelors': 1,
            'masters': 2, 'phd': 3
        };
        return map[lowerValue] ?? 0;
    }
    
    // Month
    if (lowerFeature.includes('month')) {
        const map: { [key: string]: number } = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4,
            'may': 5, 'jun': 6, 'jul': 7, 'aug': 8,
            'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
        };
        return map[lowerValue] ?? 0;
    }
    
    // Contact
    if (lowerFeature.includes('contact')) {
        const map: { [key: string]: number } = {
            'cellular': 0, 'telephone': 1, 'unknown': 2
        };
        return map[lowerValue] ?? 0;
    }
    
    // Poutcome
    if (lowerFeature.includes('poutcome')) {
        const map: { [key: string]: number } = {
            'success': 0, 'failure': 1, 'unknown': 2, 'other': 3
        };
        return map[lowerValue] ?? 0;
    }
    
    // Default: try to parse as number
    const num = parseFloat(value);
    return isNaN(num) ? 0 : num;
};

// Generate realistic example values
const generateExampleFeatures = (features: string[]): string => {
    return features.map(feature => {
        const type = getFeatureType(feature);
        const lower = feature.toLowerCase();
        
        if (type === 'categorical') {
            if (lower.includes('sex') || lower === 'gender') {
                return ['male', 'female'][Math.floor(Math.random() * 2)];
            }
            if (['default', 'housing', 'loan', 'smoker'].some(k => lower.includes(k))) {
                return ['yes', 'no'][Math.floor(Math.random() * 2)];
            }
            if (lower.includes('region')) {
                return ['north', 'south', 'east', 'west'][Math.floor(Math.random() * 4)];
            }
            if (lower.includes('job')) {
                return ['management', 'technician', 'entrepreneur', 'blue-collar', 'admin', 'services', 'retired'][Math.floor(Math.random() * 7)];
            }
            if (lower.includes('marital')) {
                return ['married', 'single', 'divorced'][Math.floor(Math.random() * 3)];
            }
            if (lower.includes('education')) {
                return ['primary', 'secondary', 'tertiary', 'unknown'][Math.floor(Math.random() * 4)];
            }
            if (lower.includes('month')) {
                return ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'][Math.floor(Math.random() * 12)];
            }
            if (lower.includes('contact')) {
                return ['cellular', 'telephone', 'unknown'][Math.floor(Math.random() * 3)];
            }
            if (lower.includes('poutcome')) {
                return ['success', 'failure', 'unknown', 'other'][Math.floor(Math.random() * 4)];
            }
            return `cat_${Math.floor(Math.random() * 5) + 1}`;
        } else {
            // Numeric
            if (lower.includes('age')) return String(Math.floor(Math.random() * 50) + 18);
            if (lower.includes('income') || lower.includes('balance')) return String(Math.floor(Math.random() * 80000) + 20000);
            if (lower.includes('bmi')) return (Math.random() * 20 + 15).toFixed(1);
            if (lower.includes('children')) return String(Math.floor(Math.random() * 4));
            if (lower.includes('duration')) return String(Math.floor(Math.random() * 300) + 50);
            if (lower.includes('campaign')) return String(Math.floor(Math.random() * 10) + 1);
            if (lower.includes('pdays')) return String(Math.floor(Math.random() * 30) - 1);
            if (lower.includes('day')) return String(Math.floor(Math.random() * 28) + 1);
            if (lower.includes('transaction_amount')) return String(Math.floor(Math.random() * 5000) + 10);
            if (lower.includes('score')) return (Math.random() * 100).toFixed(2);
            return (Math.random() * 100).toFixed(2);
        }
    }).join(', ');
};

function Predictions() {
    const navigate = useNavigate();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [models, setModels] = useState<Model[]>([]);
    const [loading, setLoading] = useState(true);
    const [predicting, setPredicting] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [prediction, setPrediction] = useState<any>(null);
    const [selectedModelDetails, setSelectedModelDetails] = useState<Model | null>(null);
    const [formData, setFormData] = useState({
        model_id: '',
        features: '',
    });
    const [featureCount, setFeatureCount] = useState(0);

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

    const handleModelChange = (event: any) => {
        const modelId = event.target.value;
        setFormData({ ...formData, model_id: modelId });
        setPrediction(null);
        setError(null);
        
        const model = models.find(m => m.id === parseInt(modelId));
        setSelectedModelDetails(model || null);
        
        if (model) {
            setFeatureCount(model.features?.length || 0);
            const example = generateExampleFeatures(model.features || []);
            setFormData(prev => ({ ...prev, features: example }));
        }
    };

    const handleGenerateExample = () => {
        if (selectedModelDetails && selectedModelDetails.features) {
            const example = generateExampleFeatures(selectedModelDetails.features);
            setFormData(prev => ({ ...prev, features: example }));
            setPrediction(null);
            setError(null);
        }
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
                .map(f => f.trim())
                .filter(f => f);

            if (selectedModelDetails && featuresArray.length !== selectedModelDetails.features.length) {
                setError(`This model requires ${selectedModelDetails.features.length} features, but you provided ${featuresArray.length}.`);
                setPredicting(false);
                return;
            }

            // Convert features to numbers - encode categorical values
            const numericFeatures: number[] = featuresArray.map((value, index) => {
                const featureName = selectedModelDetails?.features[index] || `feature_${index}`;
                const featureType = getFeatureType(featureName);
                
                if (featureType === 'categorical') {
                    return encodeCategoricalFeature(featureName, value);
                } else {
                    const num = parseFloat(value);
                    if (isNaN(num)) {
                        throw new Error(`Invalid numeric value for "${featureName}": ${value}`);
                    }
                    return num;
                }
            });

            const response = await makePrediction(parseInt(formData.model_id), numericFeatures);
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
                                    onChange={handleModelChange}
                                    label="Model"
                                >
                                    {models.length === 0 ? (
                                        <MenuItem disabled>No trained models available</MenuItem>
                                    ) : (
                                        models.map((model) => (
                                            <MenuItem key={model.id} value={model.id}>
                                                {model.name} ({model.model_type}) - {model.features?.length || 0} features
                                            </MenuItem>
                                        ))
                                    )}
                                </Select>
                            </FormControl>

                            {selectedModelDetails && (
                                <Box sx={{ mb: 2, p: 2, bgcolor: 'info.light', borderRadius: 1 }}>
                                    <Typography variant="caption" color="info.dark" display="block">
                                        <strong>Model:</strong> {selectedModelDetails.name}
                                    </Typography>
                                    <Typography variant="caption" color="info.dark" display="block">
                                        <strong>Type:</strong> {selectedModelDetails.model_type}
                                    </Typography>
                                    <Typography variant="caption" color="info.dark" display="block">
                                        <strong>Target:</strong> {selectedModelDetails.target_column}
                                    </Typography>
                                    <Divider sx={{ my: 1 }} />
                                    <Typography variant="caption" color="info.dark" display="block">
                                        <strong>Features ({selectedModelDetails.features?.length}):</strong>
                                    </Typography>
                                    <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, mt: 0.5 }}>
                                        {selectedModelDetails.features?.map((feature) => {
                                            const type = getFeatureType(feature);
                                            return (
                                                <Tooltip key={feature} title={`${type === 'categorical' ? 'Categorical' : 'Numeric'} feature`}>
                                                    <Chip
                                                        label={feature}
                                                        size="small"
                                                        color={type === 'categorical' ? 'primary' : 'secondary'}
                                                        variant="outlined"
                                                    />
                                                </Tooltip>
                                            );
                                        })}
                                    </Box>
                                    <Button 
                                        size="small" 
                                        variant="outlined" 
                                        onClick={handleGenerateExample}
                                        startIcon={<ShuffleIcon />}
                                        sx={{ mt: 1 }}
                                    >
                                        Generate Example Values
                                    </Button>
                                </Box>
                            )}

                            <TextField
                                fullWidth
                                multiline
                                rows={3}
                                label="Features (comma separated)"
                                placeholder={selectedModelDetails ? `Enter ${selectedModelDetails.features?.length} values separated by commas` : 'e.g., 35, 75000, 12, 3'}
                                value={formData.features}
                                onChange={(e) => setFormData({ ...formData, features: e.target.value })}
                                sx={{ mb: 2 }}
                                helperText={selectedModelDetails ? 
                                    `Required: ${selectedModelDetails.features?.length} values` : 
                                    'Enter numeric values separated by commas'
                                }
                                error={selectedModelDetails && formData.features ? 
                                    formData.features.split(',').filter(f => f.trim()).length !== selectedModelDetails.features.length : 
                                    false
                                }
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

                            {predicting && (
                                <Box sx={{ mt: 2 }}>
                                    <LinearProgress />
                                    <Typography variant="caption" color="text.secondary">
                                        Making prediction...
                                    </Typography>
                                </Box>
                            )}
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
                                        <Divider sx={{ mb: 2 }} />
                                        
                                        {prediction.prediction && (
                                            <Box sx={{ mb: 2, p: 2, bgcolor: 'success.light', borderRadius: 1 }}>
                                                <Typography variant="subtitle2" color="success.dark">
                                                    Prediction: {prediction.prediction.join(', ')}
                                                </Typography>
                                            </Box>
                                        )}

                                        <Typography variant="body2">
                                            <strong>Model:</strong> {prediction.model_name || 'Unknown'}
                                        </Typography>
                                        <Typography variant="body2">
                                            <strong>Model ID:</strong> {prediction.model_id || 'N/A'}
                                        </Typography>
                                        {prediction.model_type && (
                                            <Typography variant="body2">
                                                <strong>Type:</strong> {prediction.model_type}
                                            </Typography>
                                        )}
                                        
                                        <Box sx={{ mt: 2, p: 2, bgcolor: 'grey.50', borderRadius: 1 }}>
                                            <Typography variant="caption" color="text.secondary">
                                                Full Response:
                                            </Typography>
                                            <Typography variant="body2" sx={{ wordBreak: 'break-all' }}>
                                                {JSON.stringify(prediction, null, 2)}
                                            </Typography>
                                        </Box>
                                    </CardContent>
                                </Card>
                            ) : (
                                <Typography color="text.secondary" sx={{ textAlign: 'center', py: 4 }}>
                                    {selectedModelDetails ? 
                                        `Enter ${selectedModelDetails.features?.length} feature values and click "Predict" to see results` : 
                                        'Select a model and enter features to get a prediction'
                                    }
                                </Typography>
                            )}

                            {selectedModelDetails && (
                                <Alert severity="info" sx={{ mt: 2 }}>
                                    <Typography variant="caption" display="block">
                                        <strong>💡 Tip:</strong> Provide exactly <strong>{selectedModelDetails.features?.length}</strong> values
                                    </Typography>
                                    <Typography variant="caption" display="block" sx={{ mt: 0.5 }}>
                                        🟦 Blue = Use text values (e.g., "male", "female", "yes", "no")
                                    </Typography>
                                    <Typography variant="caption" display="block">
                                        🟩 Green = Use numbers (e.g., "25", "45000", "12.5")
                                    </Typography>
                                </Alert>
                            )}
                        </Paper>
                    </Grid>
                </Grid>
            </Container>
        </Box>
    );
}

export default Predictions;