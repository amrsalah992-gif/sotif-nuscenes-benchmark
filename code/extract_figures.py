#!/usr/bin/env python3
"""
Extract Individual Figures from Results Plot
Splits the 4-panel results plot into separate figures for paper
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_IMAGE = PROJECT_ROOT / 'results/sotif_anomaly_detection_results.png'
OUTPUT_DIR = PROJECT_ROOT / 'figures'
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_subplots():
    """Extract individual subplots from the 4-panel figure"""
    
    print("Loading combined figure...")
    img = mpimg.imread(INPUT_IMAGE)
    
    # Get image dimensions
    height, width, _ = img.shape
    print(f"Image size: {width}x{height} pixels")
    
    # Calculate split points (2x2 grid)
    mid_height = height // 2
    mid_width = width // 2
    
    # Define subplots with margins to exclude whitespace
    margin = 50  # pixels to trim from edges
    
    subplots = {
        'roc_curves': {
            'coords': (margin, margin, mid_width - margin, mid_height - margin),
            'title': 'ROC Curves',
            'filename': 'fig_roc_curves.png'
        },
        'score_distribution': {
            'coords': (mid_width + margin, margin, width - margin, mid_height - margin),
            'title': 'Score Distribution',
            'filename': 'fig_score_distribution.png'
        },
        'performance_comparison': {
            'coords': (margin, mid_height + margin, mid_width - margin, height - margin),
            'title': 'Performance Comparison',
            'filename': 'fig_performance_comparison.png'
        },
        'confusion_matrix': {
            'coords': (mid_width + margin, mid_height + margin, width - margin, height - margin),
            'title': 'Confusion Matrix',
            'filename': 'fig_confusion_matrix.png'
        }
    }
    
    # Extract and save each subplot
    for name, config in subplots.items():
        y1, x1, y2, x2 = config['coords']
        
        # Extract subplot
        subplot_img = img[x1:x2, y1:y2]
        
        # Save as high-resolution PNG
        output_path = OUTPUT_DIR / config['filename']
        
        plt.figure(figsize=(8, 6), dpi=300)
        plt.imshow(subplot_img)
        plt.axis('off')
        plt.tight_layout(pad=0)
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        print(f"✓ Saved {config['title']}: {output_path}")
    
    print(f"\n{'='*80}")
    print("Figure Extraction Complete!")
    print(f"{'='*80}")
    print(f"\nAll figures saved to: {OUTPUT_DIR}/")
    print(f"\nTo use in LaTeX:")
    print(f"  \\includegraphics[width=0.45\\textwidth]{{figures/fig_roc_curves.png}}")
    print(f"\nFiles created:")
    for config in subplots.values():
        print(f"  - {config['filename']}")

if __name__ == "__main__":
    try:
        extract_subplots()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
