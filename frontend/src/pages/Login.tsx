// frontend/src/pages/Login.tsx
import React, { useState } from 'react';
import {
    Box,
    Container,
    Paper,
    Typography,
    TextField,
    Button,
    Alert,
    Avatar,
    CircularProgress,
    InputAdornment,
    IconButton,
    Checkbox,
    FormControlLabel,
    Link,
    Grid,
    Divider,
} from '@mui/material';
import {
    Login as LoginIcon,
    Email as EmailIcon,
    Lock as LockIcon,
    Visibility,
    VisibilityOff,
    Dashboard as DashboardIcon,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { login } from '../api/client';

function Login() {
    const navigate = useNavigate();
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [showPassword, setShowPassword] = useState(false);
    const [rememberMe, setRememberMe] = useState(false);
    const [formData, setFormData] = useState({
        username: '',
        password: '',
    });

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!formData.username || !formData.password) {
            setError('Please enter both username and password');
            return;
        }

        try {
            setLoading(true);
            setError(null);
            await login(formData.username, formData.password);
            navigate('/');
        } catch (err: any) {
            setError(err.response?.data?.detail || 'Invalid credentials');
        } finally {
            setLoading(false);
        }
    };

    return (
        <Box
            sx={{
                minHeight: '100vh',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                background: 'linear-gradient(135deg, #0a0e1a 0%, #1a1a2e 50%, #16213e 100%)',
                position: 'relative',
                overflow: 'hidden',
            }}
        >
            {/* Animated background particles */}
            <Box
                sx={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    right: 0,
                    bottom: 0,
                    background: 'radial-gradient(circle at 20% 50%, rgba(25, 118, 210, 0.1) 0%, transparent 50%), radial-gradient(circle at 80% 50%, rgba(0, 184, 148, 0.1) 0%, transparent 50%)',
                    pointerEvents: 'none',
                }}
            />

            <Container maxWidth="lg">
                <Grid container spacing={4} alignItems="center">
                    {/* Left side - Branding */}
                    <Grid item xs={12} md={6}>
                        <Box sx={{ color: 'white', position: 'relative', zIndex: 1 }}>
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 4 }}>
                                <DashboardIcon sx={{ fontSize: 48, color: '#1976d2' }} />
                                <Typography variant="h3" fontWeight={700}>
                                    AutoML Agent
                                </Typography>
                            </Box>
                            <Typography
                                variant="h4"
                                fontWeight={600}
                                sx={{ mb: 2, lineHeight: 1.2 }}
                            >
                                Powering the Next Generation of
                                <Box component="span" sx={{ color: '#1976d2' }}>
                                    {' '}Trusted AI
                                </Box>
                            </Typography>
                            <Typography
                                variant="body1"
                                sx={{ opacity: 0.7, maxWidth: '80%', mb: 4 }}
                            >
                                Build, deploy, and scale machine learning models with
                                enterprise-grade security and performance.
                            </Typography>

                            <Grid container spacing={2}>
                                {[
                                    { icon: '🔒', text: 'Secure AI Compute' },
                                    { icon: '✅', text: 'Verifiable Infrastructure' },
                                    { icon: '🚀', text: 'Scalable Architecture' },
                                ].map((item, idx) => (
                                    <Grid item xs={12} sm={6} key={idx}>
                                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                                            <Typography variant="h6">{item.icon}</Typography>
                                            <Typography variant="body2">{item.text}</Typography>
                                        </Box>
                                    </Grid>
                                ))}
                            </Grid>
                        </Box>
                    </Grid>

                    {/* Right side - Login Form */}
                    <Grid item xs={12} md={6}>
                        <Paper
                            elevation={0}
                            sx={{
                                p: 4,
                                bgcolor: 'rgba(255,255,255,0.05)',
                                backdropFilter: 'blur(20px)',
                                border: '1px solid rgba(255,255,255,0.1)',
                                borderRadius: 3,
                                position: 'relative',
                                zIndex: 1,
                            }}
                        >
                            <Box sx={{ textAlign: 'center', mb: 4 }}>
                                <Avatar
                                    sx={{
                                        mx: 'auto',
                                        mb: 2,
                                        bgcolor: 'primary.main',
                                        width: 64,
                                        height: 64,
                                    }}
                                >
                                    <LoginIcon sx={{ fontSize: 32 }} />
                                </Avatar>
                                <Typography
                                    variant="h5"
                                    fontWeight={700}
                                    sx={{ color: 'white' }}
                                >
                                    Welcome Back
                                </Typography>
                                <Typography
                                    variant="body2"
                                    sx={{ color: 'rgba(255,255,255,0.6)' }}
                                >
                                    Sign in to access your AutoML dashboard
                                </Typography>
                            </Box>

                            {error && (
                                <Alert
                                    severity="error"
                                    sx={{ mb: 3, borderRadius: 2 }}
                                >
                                    {error}
                                </Alert>
                            )}

                            <Box component="form" onSubmit={handleSubmit}>
                                <TextField
                                    fullWidth
                                    margin="normal"
                                    required
                                    label="Username"
                                    autoComplete="username"
                                    autoFocus
                                    value={formData.username}
                                    onChange={(e) =>
                                        setFormData({ ...formData, username: e.target.value })
                                    }
                                    disabled={loading}
                                    InputProps={{
                                        startAdornment: (
                                            <InputAdornment position="start">
                                                <EmailIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
                                            </InputAdornment>
                                        ),
                                        sx: {
                                            color: 'white',
                                            '& .MuiInputLabel-root': { color: 'rgba(255,255,255,0.6)' },
                                            '& .MuiOutlinedInput-root': {
                                                '& fieldset': { borderColor: 'rgba(255,255,255,0.2)' },
                                                '&:hover fieldset': { borderColor: 'rgba(255,255,255,0.4)' },
                                            },
                                        },
                                    }}
                                />

                                <TextField
                                    fullWidth
                                    margin="normal"
                                    required
                                    label="Password"
                                    type={showPassword ? 'text' : 'password'}
                                    autoComplete="current-password"
                                    value={formData.password}
                                    onChange={(e) =>
                                        setFormData({ ...formData, password: e.target.value })
                                    }
                                    disabled={loading}
                                    InputProps={{
                                        startAdornment: (
                                            <InputAdornment position="start">
                                                <LockIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
                                            </InputAdornment>
                                        ),
                                        endAdornment: (
                                            <InputAdornment position="end">
                                                <IconButton
                                                    onClick={() => setShowPassword(!showPassword)}
                                                    sx={{ color: 'rgba(255,255,255,0.4)' }}
                                                >
                                                    {showPassword ? <VisibilityOff /> : <Visibility />}
                                                </IconButton>
                                            </InputAdornment>
                                        ),
                                        sx: {
                                            color: 'white',
                                            '& .MuiInputLabel-root': { color: 'rgba(255,255,255,0.6)' },
                                            '& .MuiOutlinedInput-root': {
                                                '& fieldset': { borderColor: 'rgba(255,255,255,0.2)' },
                                                '&:hover fieldset': { borderColor: 'rgba(255,255,255,0.4)' },
                                            },
                                        },
                                    }}
                                />

                                <Box
                                    sx={{
                                        display: 'flex',
                                        justifyContent: 'space-between',
                                        alignItems: 'center',
                                        mt: 2,
                                    }}
                                >
                                    <FormControlLabel
                                        control={
                                            <Checkbox
                                                checked={rememberMe}
                                                onChange={(e) => setRememberMe(e.target.checked)}
                                                sx={{
                                                    color: 'rgba(255,255,255,0.4)',
                                                    '&.Mui-checked': { color: 'primary.main' },
                                                }}
                                            />
                                        }
                                        label={
                                            <Typography variant="body2" sx={{ color: 'rgba(255,255,255,0.6)' }}>
                                                Remember me
                                            </Typography>
                                        }
                                    />
                                    <Link
                                        href="#"
                                        variant="body2"
                                        sx={{ color: 'primary.main', textDecoration: 'none' }}
                                    >
                                        Forgot password?
                                    </Link>
                                </Box>

                                <Button
                                    type="submit"
                                    fullWidth
                                    variant="contained"
                                    size="large"
                                    sx={{
                                        mt: 3,
                                        mb: 2,
                                        py: 1.5,
                                        fontWeight: 700,
                                        borderRadius: 2,
                                        textTransform: 'none',
                                        fontSize: '1rem',
                                        background: 'linear-gradient(135deg, #1976d2 0%, #1565c0 100%)',
                                        '&:hover': {
                                            background: 'linear-gradient(135deg, #1565c0 0%, #0d47a1 100%)',
                                        },
                                    }}
                                    disabled={loading}
                                >
                                    {loading ? (
                                        <CircularProgress size={24} sx={{ color: 'white' }} />
                                    ) : (
                                        'Sign In'
                                    )}
                                </Button>

                                <Divider sx={{ my: 2, borderColor: 'rgba(255,255,255,0.1)' }}>
                                    <Typography
                                        variant="body2"
                                        sx={{ color: 'rgba(255,255,255,0.4)', px: 2 }}
                                    >
                                        Default: admin / admin123
                                    </Typography>
                                </Divider>

                                <Typography
                                    variant="body2"
                                    sx={{ color: 'rgba(255,255,255,0.4)', textAlign: 'center' }}
                                >
                                    Don't have an account?{' '}
                                    <Link
                                        href="#"
                                        sx={{ color: 'primary.main', textDecoration: 'none' }}
                                    >
                                        Contact your administrator
                                    </Link>
                                </Typography>
                            </Box>
                        </Paper>
                    </Grid>
                </Grid>
            </Container>
        </Box>
    );
}

export default Login;