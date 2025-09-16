"""
Basic Raman Spectrum Generator

This module provides fundamental tools for generating synthetic Raman spectra
for machine learning applications, particularly focused on archaeological pigments
found in Indian rock art.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import scipy.signal
from scipy.stats import norm


class RamanSpectrumGenerator:
    """
    Generate synthetic Raman spectra with realistic peak shapes and baseline characteristics.
    
    This class creates clean Raman spectra that can serve as ground truth for
    denoising algorithms, particularly for Indian rock art pigment analysis.
    """
    
    def __init__(self, wavenumber_range: Tuple[int, int] = (200, 2000), 
                 resolution: float = 1.0):
        """
        Initialize the spectrum generator.
        
        Args:
            wavenumber_range: (min, max) wavenumber range in cm^-1
            resolution: Spectral resolution in cm^-1
        """
        self.wavenumber_min, self.wavenumber_max = wavenumber_range
        self.resolution = resolution
        self.wavenumbers = np.arange(
            self.wavenumber_min, 
            self.wavenumber_max + resolution, 
            resolution
        )
        self.n_points = len(self.wavenumbers)
    
    def gaussian_peak(self, center: float, intensity: float, width: float) -> np.ndarray:
        """
        Generate a Gaussian peak.
        
        Args:
            center: Peak center position in cm^-1
            intensity: Peak intensity (arbitrary units)
            width: Peak width (FWHM) in cm^-1
            
        Returns:
            numpy array of peak intensities
        """
        sigma = width / (2 * np.sqrt(2 * np.log(2)))  # Convert FWHM to sigma
        return intensity * np.exp(-0.5 * ((self.wavenumbers - center) / sigma) ** 2)
    
    def lorentzian_peak(self, center: float, intensity: float, width: float) -> np.ndarray:
        """
        Generate a Lorentzian peak.
        
        Args:
            center: Peak center position in cm^-1
            intensity: Peak intensity (arbitrary units)
            width: Peak width (FWHM) in cm^-1
            
        Returns:
            numpy array of peak intensities
        """
        gamma = width / 2  # Half-width at half maximum
        return intensity * (gamma**2) / ((self.wavenumbers - center)**2 + gamma**2)
    
    def pseudo_voigt_peak(self, center: float, intensity: float, width: float, 
                         eta: float = 0.5) -> np.ndarray:
        """
        Generate a pseudo-Voigt peak (linear combination of Gaussian and Lorentzian).
        
        Args:
            center: Peak center position in cm^-1
            intensity: Peak intensity (arbitrary units)
            width: Peak width (FWHM) in cm^-1
            eta: Mixing parameter (0 = pure Gaussian, 1 = pure Lorentzian)
            
        Returns:
            numpy array of peak intensities
        """
        gaussian = self.gaussian_peak(center, intensity, width)
        lorentzian = self.lorentzian_peak(center, intensity, width)
        return (1 - eta) * gaussian + eta * lorentzian
    
    def generate_baseline(self, baseline_type: str = 'polynomial', 
                         amplitude: float = 100.0, **kwargs) -> np.ndarray:
        """
        Generate baseline for the spectrum.
        
        Args:
            baseline_type: Type of baseline ('polynomial', 'exponential', 'linear')
            amplitude: Maximum baseline intensity
            **kwargs: Additional parameters for specific baseline types
            
        Returns:
            numpy array of baseline intensities
        """
        x_norm = (self.wavenumbers - self.wavenumber_min) / (
            self.wavenumber_max - self.wavenumber_min
        )
        
        if baseline_type == 'polynomial':
            degree = kwargs.get('degree', 3)
            coeffs = np.random.uniform(-0.5, 0.5, degree + 1)
            coeffs[0] = 1.0  # Ensure positive baseline
            baseline = np.polyval(coeffs, x_norm) * amplitude
        
        elif baseline_type == 'exponential':
            decay = kwargs.get('decay', 2.0)
            baseline = amplitude * np.exp(-decay * x_norm)
        
        elif baseline_type == 'linear':
            slope = kwargs.get('slope', -0.5)
            baseline = amplitude * (1 + slope * x_norm)
        
        else:
            raise ValueError(f"Unknown baseline type: {baseline_type}")
        
        return np.maximum(baseline, 0)  # Ensure non-negative
    
    def generate_clean_spectrum(self, peak_list: List[Dict], 
                               baseline_params: Optional[Dict] = None) -> Dict:
        """
        Generate a clean Raman spectrum from a list of peaks.
        
        Args:
            peak_list: List of dictionaries containing peak parameters
                      Each dict should have 'center', 'intensity', 'width', 
                      and optionally 'shape' ('gaussian', 'lorentzian', 'voigt')
            baseline_params: Parameters for baseline generation
            
        Returns:
            Dictionary containing 'wavenumbers', 'intensities', 'peaks', 'baseline'
        """
        if baseline_params is None:
            baseline_params = {'baseline_type': 'polynomial', 'amplitude': 50.0}
        
        # Generate baseline
        baseline = self.generate_baseline(**baseline_params)
        
        # Initialize spectrum with baseline
        spectrum = baseline.copy()
        peak_contributions = []
        
        # Add peaks
        for peak_params in peak_list:
            center = peak_params['center']
            intensity = peak_params['intensity']
            width = peak_params['width']
            shape = peak_params.get('shape', 'gaussian')
            
            if shape == 'gaussian':
                peak = self.gaussian_peak(center, intensity, width)
            elif shape == 'lorentzian':
                peak = self.lorentzian_peak(center, intensity, width)
            elif shape == 'voigt':
                eta = peak_params.get('eta', 0.5)
                peak = self.pseudo_voigt_peak(center, intensity, width, eta)
            else:
                raise ValueError(f"Unknown peak shape: {shape}")
            
            spectrum += peak
            peak_contributions.append(peak)
        
        return {
            'wavenumbers': self.wavenumbers,
            'intensities': spectrum,
            'baseline': baseline,
            'peaks': peak_contributions,
            'peak_params': peak_list
        }
    
    def add_instrument_broadening(self, spectrum: np.ndarray, 
                                 resolution_fwhm: float = 4.0) -> np.ndarray:
        """
        Apply instrument broadening using Gaussian convolution.
        
        Args:
            spectrum: Input spectrum intensities
            resolution_fwhm: Instrument resolution (FWHM) in cm^-1
            
        Returns:
            Broadened spectrum
        """
        # Convert FWHM to standard deviation in data points
        sigma_points = resolution_fwhm / (2.355 * self.resolution)
        
        # Create Gaussian kernel
        kernel_size = int(4 * sigma_points)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        x_kernel = np.arange(kernel_size) - kernel_size // 2
        kernel = np.exp(-0.5 * (x_kernel / sigma_points) ** 2)
        kernel /= kernel.sum()
        
        # Convolve spectrum with kernel
        broadened = scipy.signal.convolve(spectrum, kernel, mode='same')
        
        return broadened
    
    def normalize_spectrum(self, spectrum: np.ndarray, 
                          method: str = 'max') -> np.ndarray:
        """
        Normalize spectrum using various methods.
        
        Args:
            spectrum: Input spectrum intensities
            method: Normalization method ('max', 'area', 'vector', 'minmax')
            
        Returns:
            Normalized spectrum
        """
        if method == 'max':
            return spectrum / np.max(spectrum)
        elif method == 'area':
            return spectrum / np.trapz(spectrum, self.wavenumbers)
        elif method == 'vector':
            return spectrum / np.linalg.norm(spectrum)
        elif method == 'minmax':
            return (spectrum - np.min(spectrum)) / (np.max(spectrum) - np.min(spectrum))
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def plot_spectrum(self, spectrum_data: Dict, title: str = "Raman Spectrum",
                     show_components: bool = True):
        """
        Plot the generated spectrum with optional component breakdown.
        
        Args:
            spectrum_data: Dictionary from generate_clean_spectrum
            title: Plot title
            show_components: Whether to show individual peaks and baseline
        """
        plt.figure(figsize=(12, 8))
        
        # Main spectrum
        plt.plot(spectrum_data['wavenumbers'], spectrum_data['intensities'], 
                'b-', linewidth=2, label='Total Spectrum')
        
        if show_components:
            # Baseline
            plt.plot(spectrum_data['wavenumbers'], spectrum_data['baseline'], 
                    'k--', alpha=0.7, label='Baseline')
            
            # Individual peaks
            for i, peak in enumerate(spectrum_data['peaks']):
                plt.plot(spectrum_data['wavenumbers'], peak, 
                        alpha=0.5, linestyle=':', 
                        label=f"Peak {i+1} ({spectrum_data['peak_params'][i]['center']:.0f} cm⁻¹)")
        
        plt.xlabel('Wavenumber (cm⁻¹)')
        plt.ylabel('Intensity (a.u.)')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def create_example_spectrum():
    """
    Create an example Raman spectrum demonstrating the generator capabilities.
    """
    generator = RamanSpectrumGenerator(wavenumber_range=(200, 1800), resolution=1.0)
    
    # Define some example peaks (similar to hematite)
    peaks = [
        {'center': 225, 'intensity': 800, 'width': 15, 'shape': 'gaussian'},
        {'center': 247, 'intensity': 600, 'width': 12, 'shape': 'gaussian'},
        {'center': 293, 'intensity': 1000, 'width': 18, 'shape': 'voigt', 'eta': 0.3},
        {'center': 412, 'intensity': 900, 'width': 20, 'shape': 'voigt', 'eta': 0.4},
        {'center': 613, 'intensity': 700, 'width': 25, 'shape': 'gaussian'},
    ]
    
    # Generate spectrum
    baseline_params = {
        'baseline_type': 'polynomial', 
        'amplitude': 100, 
        'degree': 2
    }
    
    spectrum_data = generator.generate_clean_spectrum(peaks, baseline_params)
    
    # Add instrument broadening
    spectrum_data['intensities'] = generator.add_instrument_broadening(
        spectrum_data['intensities'], resolution_fwhm=4.0
    )
    
    # Normalize
    spectrum_data['intensities'] = generator.normalize_spectrum(
        spectrum_data['intensities'], method='max'
    )
    
    return generator, spectrum_data


if __name__ == "__main__":
    # Create and plot example spectrum
    generator, spectrum_data = create_example_spectrum()
    generator.plot_spectrum(spectrum_data, 
                           title="Example Synthetic Raman Spectrum (Hematite-like)")