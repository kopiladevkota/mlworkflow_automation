// frontend/src/pages/Home.tsx
import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
    Box,
    Container,
    Typography,
    Button,
    Grid,
    Card,
    CardContent,
    AppBar,
    Toolbar,
    IconButton,
    Menu,
    MenuItem,
    Avatar,
    useTheme,
    alpha,
    Paper,
    Chip,
    Divider,
} from '@mui/material';
import {
    Dashboard as DashboardIcon,
    Folder as FolderIcon,
    Storage as StorageIcon,
    ModelTraining as ModelIcon,
    Science as ScienceIcon,
    AccountCircle,
    Menu as MenuIcon,
    Analytics as AnalyticsIcon,
    Speed as SpeedIcon,
    Security as SecurityIcon,
    TrendingUp as TrendingUpIcon,
    ArrowForward as ArrowForwardIcon,
    CheckCircle as CheckCircleIcon,
    Logout as LogoutIcon,
} from '@mui/icons-material';
import { getProjects, getModels, getDatasets, logout } from '../api/client';

interface StatCardProps {
    icon: React.ReactNode;
    title: string;
    value: number | string;
    color: string;
    onClick?: () => void;
}

const StatCard: React.FC<StatCardProps> = ({ icon, title, value, color, onClick }) => (
    <Card
        sx={{
            cursor: 'pointer',
            transition: 'all 0.3s ease-in-out',
            '&:hover': {
                transform: 'translateY(-8px)',
                boxShadow: (theme) => theme.shadows[8],
            },
            position: 'relative',
            overflow: 'hidden',
            background: `linear-gradient(135deg, ${color}10 0%, ${color}05 100%)`,
            border: `1px solid ${color}30`,
        }}
        onClick={onClick}
    >
        <CardContent>
            <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <Box>
                    <Typography variant="body2" color="text.secondary" sx={{ fontWeight: 500 }}>
                        {title}
                    </Typography>
                    <Typography variant="h3" sx={{ fontWeight: 700, mt: 1, color: color }}>
                        {value}
                    </Typography>
                </Box>
                <Box
                    sx={{
                        p: 1.5,
                        borderRadius: '50%',
                        background: `${color}20`,
                        color: color,
                    }}
                >
                    {icon}
                </Box>
            </Box>
            <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                Click to manage {title.toLowerCase()}
            </Typography>
        </CardContent>
    </Card>
);

interface FeatureCardProps {
    icon: React.ReactNode;
    title: string;
    description: string;
    color: string;
}

const FeatureCard: React.FC<FeatureCardProps> = ({ icon, title, description, color }) => (
    <Card
        sx={{
            p: 3,
            height: '100%',
            transition: 'all 0.3s ease-in-out',
            '&:hover': {
                transform: 'translateY(-4px)',
                boxShadow: (theme) => theme.shadows[6],
            },
            background: `linear-gradient(135deg, ${color}08 0%, transparent 100%)`,
            border: `1px solid ${color}20`,
        }}
    >
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 2 }}>
            <Box
                sx={{
                    p: 1.5,
                    borderRadius: '12px',
                    background: `${color}15`,
                    color: color,
                }}
            >
                {icon}
            </Box>
            <Typography variant="h6" sx={{ fontWeight: 600 }}>
                {title}
            </Typography>
        </Box>
        <Typography variant="body2" color="text.secondary">
            {description}
        </Typography>
    </Card>
);

function Home() {
    const navigate = useNavigate();
    const theme = useTheme();
    const [anchorEl, setAnchorEl] = useState<null | HTMLElement>(null);
    const [stats, setStats] = useState({
        projects: 0,
        datasets: 0,
        models: 0,
    });
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        fetchStats();
    }, []);

    const fetchStats = async () => {
        try {
            const [projectsRes, datasetsRes, modelsRes] = await Promise.all([
                getProjects(),
                getDatasets(),
                getModels(),
            ]);
            setStats({
                projects: projectsRes.data.results?.length || 0,
                datasets: datasetsRes.data.results?.length || 0,
                models: modelsRes.data.results?.length || 0,
            });
        } catch (error) {
            console.error('Error fetching stats:', error);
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

    const handleNavigate = (path: string) => {
        navigate(path);
    };

    return (
        <Box sx={{ minHeight: '100vh', bgcolor: '#f8fafc' }}>
            {/* Navbar */}
            <AppBar
                position="sticky"
                elevation={0}
                sx={{
                    bgcolor: 'rgba(255,255,255,0.9)',
                    backdropFilter: 'blur(12px)',
                    borderBottom: '1px solid',
                    borderColor: 'divider',
                }}
            >
                <Toolbar sx={{ justifyContent: 'space-between' }}>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        <DashboardIcon sx={{ color: 'primary.main', fontSize: 32 }} />
                        <Typography variant="h6" sx={{ fontWeight: 700, color: 'text.primary' }}>
                            AutoML Agent
                        </Typography>
                        <Chip
                            label="AI-Powered"
                            size="small"
                            sx={{
                                ml: 1,
                                bgcolor: 'primary.main',
                                color: 'white',
                                fontWeight: 600,
                            }}
                        />
                    </Box>

                    <Box sx={{ display: { xs: 'none', md: 'flex' }, gap: 1 }}>
                        <Button color="inherit" onClick={() => handleNavigate('/')}>
                            Dashboard
                        </Button>
                        <Button color="inherit" onClick={() => handleNavigate('/projects')}>
                            Projects
                        </Button>
                        <Button color="inherit" onClick={() => handleNavigate('/datasets')}>
                            Datasets
                        </Button>
                        <Button color="inherit" onClick={() => handleNavigate('/models')}>
                            Models
                        </Button>
                        <Button color="inherit" onClick={() => handleNavigate('/predict')}>
                            Predictions
                        </Button>
                        <Button 
                            color="inherit" 
                            onClick={() => window.open('http://127.0.0.1:8000/admin/', '_blank')}
                            sx={{ color: '#ffd700' }}
                        >
                            ⚙️ Admin
                        </Button>
                    </Box>

                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        {/* LOGOUT BUTTON */}
                        <Button
                            variant="outlined"
                            color="error"
                            size="small"
                            onClick={handleLogout}
                            startIcon={<LogoutIcon />}
                            sx={{ 
                                borderRadius: 2,
                                textTransform: 'none',
                                borderColor: 'rgba(255,0,0,0.3)',
                                '&:hover': {
                                    borderColor: 'red',
                                    bgcolor: 'rgba(255,0,0,0.05)'
                                },
                                display: { xs: 'none', md: 'flex' }
                            }}
                        >
                            Logout
                        </Button>
                        
                        <IconButton onClick={handleMenu} color="inherit">
                            <AccountCircle />
                        </IconButton>
                        
                        <Menu
                            anchorEl={anchorEl}
                            open={Boolean(anchorEl)}
                            onClose={handleClose}
                        >
                            <MenuItem onClick={() => {
                                handleClose();
                                window.open('http://127.0.0.1:8000/admin/', '_blank');
                            }}>
                                ⚙️ Admin Panel
                            </MenuItem>
                            <MenuItem onClick={() => {
                                handleClose();
                                handleLogout();
                            }} sx={{ color: 'error.main' }}>
                                <LogoutIcon sx={{ mr: 1, fontSize: 18 }} />
                                Logout
                            </MenuItem>
                        </Menu>
                    </Box>
                </Toolbar>
            </AppBar>

            {/* Hero Section */}
            <Box
                sx={{
                    background: `linear-gradient(135deg, ${theme.palette.primary.main} 0%, ${theme.palette.primary.dark} 100%)`,
                    color: 'white',
                    py: 8,
                    position: 'relative',
                    overflow: 'hidden',
                }}
            >
                <Container maxWidth="lg">
                    <Grid container spacing={4} alignItems="center">
                        <Grid item xs={12} md={7}>
                            <Typography
                                variant="h1"
                                sx={{
                                    fontSize: { xs: '2.5rem', md: '3.5rem' },
                                    fontWeight: 800,
                                    mb: 2,
                                    lineHeight: 1.2,
                                }}
                            >
                                Powering the Next Generation of
                                <Box component="span" sx={{ color: '#90caf9' }}>
                                    {' '}AI
                                </Box>
                            </Typography>
                            <Typography
                                variant="h6"
                                sx={{
                                    opacity: 0.9,
                                    mb: 4,
                                    maxWidth: '90%',
                                    fontWeight: 400,
                                }}
                            >
                                Build, deploy, and scale machine learning models with our
                                enterprise-grade AutoML platform. Trusted by teams building
                                the future of AI.
                            </Typography>
                            <Box sx={{ display: 'flex', gap: 2, flexWrap: 'wrap' }}>
                                <Button
                                    variant="contained"
                                    size="large"
                                    sx={{
                                        bgcolor: 'white',
                                        color: 'primary.main',
                                        fontWeight: 700,
                                        px: 4,
                                        '&:hover': {
                                            bgcolor: 'rgba(255,255,255,0.9)',
                                        },
                                    }}
                                    onClick={() => handleNavigate('/projects')}
                                >
                                    Get Started
                                    <ArrowForwardIcon sx={{ ml: 1 }} />
                                </Button>
                                <Button
                                    variant="outlined"
                                    size="large"
                                    sx={{
                                        borderColor: 'white',
                                        color: 'white',
                                        fontWeight: 600,
                                        '&:hover': {
                                            borderColor: 'rgba(255,255,255,0.7)',
                                            bgcolor: 'rgba(255,255,255,0.1)',
                                        },
                                    }}
                                    onClick={() => handleNavigate('/models')}
                                >
                                    View Platform
                                </Button>
                            </Box>
                        </Grid>
                        <Grid item xs={12} md={5}>
                            <Box
                                sx={{
                                    p: 3,
                                    bgcolor: 'rgba(255,255,255,0.1)',
                                    borderRadius: 3,
                                    backdropFilter: 'blur(12px)',
                                    border: '1px solid rgba(255,255,255,0.2)',
                                }}
                            >
                                <Grid container spacing={2}>
                                    <Grid item xs={6}>
                                        <Paper
                                            sx={{
                                                p: 2,
                                                bgcolor: 'rgba(255,255,255,0.1)',
                                                color: 'white',
                                                textAlign: 'center',
                                            }}
                                        >
                                            <Typography variant="h4" fontWeight={700}>
                                                99.9%
                                            </Typography>
                                            <Typography variant="caption">System Uptime</Typography>
                                        </Paper>
                                    </Grid>
                                    <Grid item xs={6}>
                                        <Paper
                                            sx={{
                                                p: 2,
                                                bgcolor: 'rgba(255,255,255,0.1)',
                                                color: 'white',
                                                textAlign: 'center',
                                            }}
                                        >
                                            <Typography variant="h4" fontWeight={700}>
                                                10x
                                            </Typography>
                                            <Typography variant="caption">Faster Processing</Typography>
                                        </Paper>
                                    </Grid>
                                    <Grid item xs={6}>
                                        <Paper
                                            sx={{
                                                p: 2,
                                                bgcolor: 'rgba(255,255,255,0.1)',
                                                color: 'white',
                                                textAlign: 'center',
                                            }}
                                        >
                                            <Typography variant="h4" fontWeight={700}>
                                                85%
                                            </Typography>
                                            <Typography variant="caption">Time Saved</Typography>
                                        </Paper>
                                    </Grid>
                                    <Grid item xs={6}>
                                        <Paper
                                            sx={{
                                                p: 2,
                                                bgcolor: 'rgba(255,255,255,0.1)',
                                                color: 'white',
                                                textAlign: 'center',
                                            }}
                                        >
                                            <Typography variant="h4" fontWeight={700}>
                                                50k+
                                            </Typography>
                                            <Typography variant="caption">Tasks Automated</Typography>
                                        </Paper>
                                    </Grid>
                                </Grid>
                            </Box>
                        </Grid>
                    </Grid>
                </Container>
            </Box>

            {/* Stats Section */}
            <Container maxWidth="lg" sx={{ mt: -4, mb: 6 }}>
                <Grid container spacing={3}>
                    <Grid item xs={12} sm={6} md={3}>
                        <StatCard
                            icon={<FolderIcon fontSize="large" />}
                            title="Projects"
                            value={stats.projects}
                            color={theme.palette.primary.main}
                            onClick={() => handleNavigate('/projects')}
                        />
                    </Grid>
                    <Grid item xs={12} sm={6} md={3}>
                        <StatCard
                            icon={<StorageIcon fontSize="large" />}
                            title="Datasets"
                            value={stats.datasets}
                            color={theme.palette.secondary.main}
                            onClick={() => handleNavigate('/datasets')}
                        />
                    </Grid>
                    <Grid item xs={12} sm={6} md={3}>
                        <StatCard
                            icon={<ModelIcon fontSize="large" />}
                            title="Models"
                            value={stats.models}
                            color="#00b894"
                            onClick={() => handleNavigate('/models')}
                        />
                    </Grid>
                    <Grid item xs={12} sm={6} md={3}>
                        <StatCard
                            icon={<ScienceIcon fontSize="large" />}
                            title="Predictions"
                            value={stats.models > 0 ? stats.models : '—'}
                            color="#fdcb6e"
                            onClick={() => handleNavigate('/predict')}
                        />
                    </Grid>
                </Grid>
            </Container>

            {/* Features Section */}
            <Container maxWidth="lg" sx={{ mb: 8 }}>
                <Box textAlign="center" sx={{ mb: 4 }}>
                    <Typography variant="h4" fontWeight={700} gutterBottom>
                        Powerful Features Built to Deliver Trusted AI
                    </Typography>
                    <Typography variant="body1" color="text.secondary" sx={{ maxWidth: '600px', mx: 'auto' }}>
                        Our platform combines security, transparency, and performance to help
                        teams build and scale artificial intelligence services.
                    </Typography>
                </Box>
                <Grid container spacing={3}>
                    <Grid item xs={12} md={4}>
                        <FeatureCard
                            icon={<SecurityIcon />}
                            title="Secure AI Compute"
                            description="Enterprise-grade security for AI workloads, ensuring data privacy and compliance with industry standards."
                            color={theme.palette.primary.main}
                        />
                    </Grid>
                    <Grid item xs={12} md={4}>
                        <FeatureCard
                            icon={<SpeedIcon />}
                            title="Verifiable Infrastructure"
                            description="Secure, verifiable infrastructure for AI workloads, ensuring data integrity and full compliance."
                            color="#00b894"
                        />
                    </Grid>
                    <Grid item xs={12} md={4}>
                        <FeatureCard
                            icon={<TrendingUpIcon />}
                            title="Scalable Architecture"
                            description="Scalable architecture for AI workloads, ensuring high performance and reliability at any scale."
                            color="#fdcb6e"
                        />
                    </Grid>
                </Grid>
            </Container>

            {/* How It Works */}
            <Box sx={{ bgcolor: 'white', py: 6 }}>
                <Container maxWidth="lg">
                    <Box textAlign="center" sx={{ mb: 4 }}>
                        <Typography variant="h4" fontWeight={700} gutterBottom>
                            How Our Platform Works
                        </Typography>
                        <Typography variant="body1" color="text.secondary">
                            From data to deployment in minutes
                        </Typography>
                    </Box>
                    <Grid container spacing={3}>
                        {[
                            { icon: <StorageIcon />, title: 'Upload Data', desc: 'Upload your dataset in CSV format' },
                            { icon: <ModelIcon />, title: 'Create Model', desc: 'Select features and target column' },
                            { icon: <ScienceIcon />, title: 'Train Model', desc: 'AutoML trains the best model' },
                            { icon: <AnalyticsIcon />, title: 'Deploy & Predict', desc: 'Make predictions with one click' },
                        ].map((item, index) => (
                            <Grid item xs={12} sm={6} md={3} key={index}>
                                <Box textAlign="center">
                                    <Box
                                        sx={{
                                            p: 2,
                                            borderRadius: '50%',
                                            bgcolor: `${theme.palette.primary.main}15`,
                                            color: 'primary.main',
                                            display: 'inline-flex',
                                            mb: 2,
                                        }}
                                    >
                                        {item.icon}
                                    </Box>
                                    <Typography variant="h6" fontWeight={600}>
                                        {item.title}
                                    </Typography>
                                    <Typography variant="body2" color="text.secondary">
                                        {item.desc}
                                    </Typography>
                                </Box>
                            </Grid>
                        ))}
                    </Grid>
                </Container>
            </Box>

            {/* CTA Section */}
            <Box
                sx={{
                    background: `linear-gradient(135deg, ${theme.palette.primary.main} 0%, ${theme.palette.primary.dark} 100%)`,
                    color: 'white',
                    py: 6,
                    textAlign: 'center',
                }}
            >
                <Container maxWidth="md">
                    <Typography variant="h4" fontWeight={700} gutterBottom>
                        Ready to Build the Future of AI?
                    </Typography>
                    <Typography variant="body1" sx={{ opacity: 0.9, mb: 3 }}>
                        Join thousands of teams using our platform to build trusted AI solutions.
                    </Typography>
                    <Button
                        variant="contained"
                        size="large"
                        sx={{
                            bgcolor: 'white',
                            color: 'primary.main',
                            fontWeight: 700,
                            px: 6,
                            '&:hover': {
                                bgcolor: 'rgba(255,255,255,0.9)',
                            },
                        }}
                        onClick={() => handleNavigate('/projects')}
                    >
                        Get Started Now
                        <ArrowForwardIcon sx={{ ml: 1 }} />
                    </Button>
                </Container>
            </Box>

            {/* Footer */}
            <Box
                component="footer"
                sx={{
                    py: 4,
                    bgcolor: '#0a0e1a',
                    color: 'white',
                }}
            >
                <Container maxWidth="lg">
                    <Grid container spacing={4}>
                        <Grid item xs={12} md={4}>
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 2 }}>
                                <DashboardIcon sx={{ color: 'primary.main' }} />
                                <Typography variant="h6" fontWeight={700}>
                                    AutoML Agent
                                </Typography>
                            </Box>
                            <Typography variant="body2" sx={{ opacity: 0.7 }}>
                                Building the foundation of trusted artificial intelligence.
                            </Typography>
                        </Grid>
                        <Grid item xs={12} md={8}>
                            <Grid container spacing={2}>
                                {[
                                    { title: 'Product', items: ['Projects', 'Datasets', 'Models'] },
                                    { title: 'Company', items: ['About', 'Careers', 'Contact'] },
                                    { title: 'Resources', items: ['Documentation', 'API', 'Support'] },
                                ].map((section, idx) => (
                                    <Grid item xs={4} key={idx}>
                                        <Typography variant="subtitle2" fontWeight={600} gutterBottom>
                                            {section.title}
                                        </Typography>
                                        {section.items.map((item) => (
                                            <Typography
                                                key={item}
                                                variant="body2"
                                                sx={{ opacity: 0.7, cursor: 'pointer', '&:hover': { opacity: 1 } }}
                                                onClick={() => {
                                                    if (item === 'Projects') handleNavigate('/projects');
                                                    else if (item === 'Datasets') handleNavigate('/datasets');
                                                    else if (item === 'Models') handleNavigate('/models');
                                                }}
                                            >
                                                {item}
                                            </Typography>
                                        ))}
                                    </Grid>
                                ))}
                            </Grid>
                        </Grid>
                    </Grid>
                    <Divider sx={{ my: 3, borderColor: 'rgba(255,255,255,0.1)' }} />
                    <Typography variant="body2" sx={{ opacity: 0.5, textAlign: 'center' }}>
                        © 2026 AutoML Agent. All rights reserved. Powering the Next Generation of Trusted AI.
                    </Typography>
                </Container>
            </Box>
        </Box>
    );
}

export default Home;