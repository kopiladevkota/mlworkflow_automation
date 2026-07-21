// frontend/src/App.tsx
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import Login from './pages/Login';
import Home from './pages/Home';
import Projects from './components/Projects';
import Datasets from './components/Datasets';
import Models from './components/Models';
import Predictions from './components/Predictions';

const theme = createTheme({
    palette: {
        primary: {
            main: '#1976d2',
            light: '#42a5f5',
            dark: '#1565c0',
        },
        secondary: {
            main: '#00b894',
            light: '#55efc4',
            dark: '#00b894',
        },
        background: {
            default: '#f8fafc',
        },
    },
    typography: {
        fontFamily: '"Inter", "Roboto", "Helvetica", "Arial", sans-serif',
        h1: {
            fontWeight: 800,
        },
        h2: {
            fontWeight: 700,
        },
        h3: {
            fontWeight: 700,
        },
        h4: {
            fontWeight: 700,
        },
        h5: {
            fontWeight: 600,
        },
        h6: {
            fontWeight: 600,
        },
    },
    shape: {
        borderRadius: 12,
    },
    components: {
        MuiButton: {
            styleOverrides: {
                root: {
                    textTransform: 'none',
                    fontWeight: 600,
                },
            },
        },
        MuiCard: {
            styleOverrides: {
                root: {
                    borderRadius: 16,
                },
            },
        },
    },
});

function App() {
    const isAuthenticated = !!localStorage.getItem('access_token');

    return (
        <ThemeProvider theme={theme}>
            <CssBaseline />
            <Router>
                <Routes>
                    <Route path="/login" element={<Login />} />
                    <Route
                        path="/"
                        element={isAuthenticated ? <Home /> : <Navigate to="/login" />}
                    />
                    <Route
                        path="/projects"
                        element={isAuthenticated ? <Projects /> : <Navigate to="/login" />}
                    />
                    <Route
                        path="/datasets"
                        element={isAuthenticated ? <Datasets /> : <Navigate to="/login" />}
                    />
                    <Route
                        path="/models"
                        element={isAuthenticated ? <Models /> : <Navigate to="/login" />}
                    />
                    <Route
                        path="/predict"
                        element={isAuthenticated ? <Predictions /> : <Navigate to="/login" />}
                    />
                </Routes>
            </Router>
        </ThemeProvider>
    );
}

export default App;