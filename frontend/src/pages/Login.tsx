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
    Tab,
    Tabs,
} from '@mui/material';
import {
    Login as LoginIcon,
    Email as EmailIcon,
    Lock as LockIcon,
    Visibility,
    VisibilityOff,
    Dashboard as DashboardIcon,
    PersonAdd as PersonAddIcon,
    Person as PersonIcon,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { login, register } from '../api/client';

interface TabPanelProps {
    children?: React.ReactNode;
    index: number;
    value: number;
}

function TabPanel(props: TabPanelProps) {
    const { children, value, index, ...other } = props;
    return (
        <div
            role="tabpanel"
            hidden={value !== index}
            id={`auth-tabpanel-${index}`}
            aria-labelledby={`auth-tab-${index}`}
            {...other}
        >
            {value === index && <Box sx={{ pt: 2 }}>{children}</Box>}
        </div>
    );
}

function Login() {
    const navigate = useNavigate();
    const [tabValue, setTabValue] = useState(0);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [success, setSuccess] = useState<string | null>(null);
    const [showPassword, setShowPassword] = useState(false);
    const [showConfirmPassword, setShowConfirmPassword] = useState(false);
    const [rememberMe, setRememberMe] = useState(false);
    
    // Login form
    const [loginData, setLoginData] = useState({
        username: '',
        password: '',
    });

    // Register form
    const [registerData, setRegisterData] = useState({
        username: '',
        email: '',
        password: '',
        confirmPassword: '',
    });

    const handleTabChange = (event: React.SyntheticEvent, newValue: number) => {
        setTabValue(newValue);
        setError(null);
        setSuccess(null);
    };

    // ============ LOGIN HANDLER ============
    const handleLogin = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!loginData.username || !loginData.password) {
            setError('Please enter both username and password');
            return;
        }

        try {
            setLoading(true);
            setError(null);
            const response = await login(loginData.username, loginData.password);
            console.log('✅ Login successful:', response);
            
            // Force navigation to home page
            window.location.href = '/';
        } catch (err: any) {
            console.error('❌ Login error:', err);
            setError(err.response?.data?.detail || 'Invalid credentials. Please try again.');
        } finally {
            setLoading(false);
        }
    };

    // ============ REGISTER HANDLER ============
    const handleRegister = async (e: React.FormEvent) => {
        e.preventDefault();
        
        // Validation
        if (!registerData.username || !registerData.email || !registerData.password) {
            setError('Please fill in all required fields');
            return;
        }

        if (registerData.password !== registerData.confirmPassword) {
            setError('Passwords do not match');
            return;
        }

        if (registerData.password.length < 6) {
            setError('Password must be at least 6 characters long');
            return;
        }

        try {
            setLoading(true);
            setError(null);
            setSuccess(null);
            
            const response = await register({
                username: registerData.username,
                email: registerData.email,
                password: registerData.password,
                password2: registerData.confirmPassword,
            });
            
            console.log('✅ Registration successful:', response);
            setSuccess('Account created successfully! Please login.');
            
            // Clear registration form
            setRegisterData({
                username: '',
                email: '',
                password: '',
                confirmPassword: '',
            });
            
            // Switch to login tab after 2 seconds
            setTimeout(() => {
                setTabValue(0);
                setSuccess(null);
                // Pre-fill username for convenience
                setLoginData(prev => ({ ...prev, username: registerData.username }));
            }, 2000);
            
        } catch (err: any) {
            console.error('❌ Registration error:', err);
            const errorMsg = err.response?.data?.detail || 
                           err.response?.data?.message ||
                           'Registration failed. Please try again.';
            setError(errorMsg);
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
            {/* Animated background */}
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

                    {/* Right side - Auth Form */}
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
                            <Box sx={{ textAlign: 'center', mb: 3 }}>
                                <Typography
                                    variant="h5"
                                    fontWeight={700}
                                    sx={{ color: 'white' }}
                                >
                                    Welcome to AutoML Agent
                                </Typography>
                                <Typography
                                    variant="body2"
                                    sx={{ color: 'rgba(255,255,255,0.6)' }}
                                >
                                    {tabValue === 0 ? 'Sign in to your account' : 'Create a new account'}
                                </Typography>
                            </Box>

                            {/* Tabs */}
                            <Tabs
                                value={tabValue}
                                onChange={handleTabChange}
                                variant="fullWidth"
                                sx={{
                                    mb: 2,
                                    '& .MuiTab-root': {
                                        color: 'rgba(255,255,255,0.5)',
                                        fontWeight: 600,
                                        '&.Mui-selected': {
                                            color: '#1976d2',
                                        },
                                    },
                                    '& .MuiTabs-indicator': {
                                        backgroundColor: '#1976d2',
                                    },
                                }}
                            >
                                <Tab icon={<LoginIcon />} label="Sign In" />
                                <Tab icon={<PersonAddIcon />} label="Sign Up" />
                            </Tabs>

                            {error && (
                                <Alert severity="error" sx={{ mb: 2, borderRadius: 2 }}>
                                    {error}
                                </Alert>
                            )}

                            {success && (
                                <Alert severity="success" sx={{ mb: 2, borderRadius: 2 }}>
                                    {success}
                                </Alert>
                            )}

                            {/* Login Tab */}
                            <TabPanel value={tabValue} index={0}>
                                <Box component="form" onSubmit={handleLogin}>
                                    <TextField
                                        fullWidth
                                        margin="normal"
                                        required
                                        label="Username"
                                        autoComplete="username"
                                        autoFocus
                                        value={loginData.username}
                                        onChange={(e) =>
                                            setLoginData({ ...loginData, username: e.target.value })
                                        }
                                        disabled={loading}
                                        InputProps={{
                                            startAdornment: (
                                                <InputAdornment position="start">
                                                    <PersonIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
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
                                        value={loginData.password}
                                        onChange={(e) =>
                                            setLoginData({ ...loginData, password: e.target.value })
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
                                            mt: 1,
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
                                            mt: 2,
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
                                </Box>
                            </TabPanel>

                            {/* Register Tab */}
                            <TabPanel value={tabValue} index={1}>
                                <Box component="form" onSubmit={handleRegister}>
                                    <TextField
                                        fullWidth
                                        margin="normal"
                                        required
                                        label="Username"
                                        autoComplete="username"
                                        value={registerData.username}
                                        onChange={(e) =>
                                            setRegisterData({ ...registerData, username: e.target.value })
                                        }
                                        disabled={loading}
                                        InputProps={{
                                            startAdornment: (
                                                <InputAdornment position="start">
                                                    <PersonIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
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
                                        label="Email"
                                        type="email"
                                        autoComplete="email"
                                        value={registerData.email}
                                        onChange={(e) =>
                                            setRegisterData({ ...registerData, email: e.target.value })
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
                                        type={showConfirmPassword ? 'text' : 'password'}
                                        value={registerData.password}
                                        onChange={(e) =>
                                            setRegisterData({ ...registerData, password: e.target.value })
                                        }
                                        disabled={loading}
                                        helperText="Password must be at least 6 characters"
                                        InputProps={{
                                            startAdornment: (
                                                <InputAdornment position="start">
                                                    <LockIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
                                                </InputAdornment>
                                            ),
                                            endAdornment: (
                                                <InputAdornment position="end">
                                                    <IconButton
                                                        onClick={() => setShowConfirmPassword(!showConfirmPassword)}
                                                        sx={{ color: 'rgba(255,255,255,0.4)' }}
                                                    >
                                                        {showConfirmPassword ? <VisibilityOff /> : <Visibility />}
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

                                    <TextField
                                        fullWidth
                                        margin="normal"
                                        required
                                        label="Confirm Password"
                                        type={showConfirmPassword ? 'text' : 'password'}
                                        value={registerData.confirmPassword}
                                        onChange={(e) =>
                                            setRegisterData({ ...registerData, confirmPassword: e.target.value })
                                        }
                                        disabled={loading}
                                        InputProps={{
                                            startAdornment: (
                                                <InputAdornment position="start">
                                                    <LockIcon sx={{ color: 'rgba(255,255,255,0.4)' }} />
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

                                    <Button
                                        type="submit"
                                        fullWidth
                                        variant="contained"
                                        size="large"
                                        sx={{
                                            mt: 2,
                                            py: 1.5,
                                            fontWeight: 700,
                                            borderRadius: 2,
                                            textTransform: 'none',
                                            fontSize: '1rem',
                                            background: 'linear-gradient(135deg, #00b894 0%, #00a381 100%)',
                                            '&:hover': {
                                                background: 'linear-gradient(135deg, #00a381 0%, #00856a 100%)',
                                            },
                                        }}
                                        disabled={loading}
                                    >
                                        {loading ? (
                                            <CircularProgress size={24} sx={{ color: 'white' }} />
                                        ) : (
                                            'Create Account'
                                        )}
                                    </Button>

                                    <Typography
                                        variant="body2"
                                        sx={{ color: 'rgba(255,255,255,0.4)', textAlign: 'center', mt: 2 }}
                                    >
                                        Already have an account?{' '}
                                        <Link
                                            href="#"
                                            onClick={() => setTabValue(0)}
                                            sx={{ color: 'primary.main', textDecoration: 'none' }}
                                        >
                                            Sign in
                                        </Link>
                                    </Typography>
                                </Box>
                            </TabPanel>
                        </Paper>
                    </Grid>
                </Grid>
            </Container>
        </Box>
    );
}

export default Login;