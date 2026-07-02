#!/usr/bin/env python3
"""
Generate SOTIF Framework Diagram for Paper 2
Creates a professional flowchart showing the 5-phase SOTIF-aware dataset curation framework
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Set up the figure with high DPI for publication quality
fig, ax = plt.subplots(1, 1, figsize=(10, 8), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 10)
ax.axis('off')

# Define colors
color_phase = '#4A90E2'  # Blue for phase boxes
color_arrow = '#333333'  # Dark gray for arrows
color_text = '#FFFFFF'   # White text
color_detail = '#E8F4F8'  # Light blue for detail boxes

# Title
ax.text(5, 9.5, 'SOTIF-Aware Dataset Curation Framework', 
        ha='center', va='top', fontsize=16, fontweight='bold')

# Phase 1: SOTIF Scenario Analysis
phase1 = FancyBboxPatch((0.5, 7.5), 4, 1.2, boxstyle="round,pad=0.1", 
                        facecolor=color_phase, edgecolor='black', linewidth=2)
ax.add_patch(phase1)
ax.text(2.5, 8.3, 'Phase 1: SOTIF Scenario Analysis', 
        ha='center', va='center', fontsize=10, fontweight='bold', color=color_text)
ax.text(2.5, 7.9, '• ODD Definition  • Triggering Conditions', 
        ha='center', va='center', fontsize=8, color=color_text)
ax.text(2.5, 7.6, '• SOTIF Classification  • Risk Prioritization',
        ha='center', va='center', fontsize=8, color=color_text)

# Arrow 1
arrow1 = FancyArrowPatch((2.5, 7.5), (2.5, 6.8),
                        arrowstyle='->', mutation_scale=20, 
                        linewidth=2, color=color_arrow)
ax.add_patch(arrow1)

# Phase 2: Dataset Requirements Derivation
phase2 = FancyBboxPatch((0.5, 5.6), 4, 1.2, boxstyle="round,pad=0.1",
                        facecolor=color_phase, edgecolor='black', linewidth=2)
ax.add_patch(phase2)
ax.text(2.5, 6.4, 'Phase 2: Dataset Requirements', 
        ha='center', va='center', fontsize=10, fontweight='bold', color=color_text)
ax.text(2.5, 6.0, '• Feature Mapping  • Coverage Requirements', 
        ha='center', va='center', fontsize=8, color=color_text)
ax.text(2.5, 5.7, '• Diversity Dimensions  • Quality Targets',
        ha='center', va='center', fontsize=8, color=color_text)

# Arrow 2
arrow2 = FancyArrowPatch((2.5, 5.6), (2.5, 4.9),
                        arrowstyle='->', mutation_scale=20,
                        linewidth=2, color=color_arrow)
ax.add_patch(arrow2)

# Phase 3: Data Collection Strategy
phase3 = FancyBboxPatch((0.5, 3.7), 4, 1.2, boxstyle="round,pad=0.1",
                        facecolor=color_phase, edgecolor='black', linewidth=2)
ax.add_patch(phase3)
ax.text(2.5, 4.5, 'Phase 3: Data Collection Strategy', 
        ha='center', va='center', fontsize=10, fontweight='bold', color=color_text)
ax.text(2.5, 4.1, '• Source Identification  • Sampling Strategy', 
        ha='center', va='center', fontsize=8, color=color_text)
ax.text(2.5, 3.8, '• Real-world  • Simulation  • Edge Case Mining',
        ha='center', va='center', fontsize=8, color=color_text)

# Arrow 3
arrow3 = FancyArrowPatch((2.5, 3.7), (2.5, 3.0),
                        arrowstyle='->', mutation_scale=20,
                        linewidth=2, color=color_arrow)
ax.add_patch(arrow3)

# Phase 4: Dataset Construction
phase4 = FancyBboxPatch((0.5, 1.8), 4, 1.2, boxstyle="round,pad=0.1",
                        facecolor=color_phase, edgecolor='black', linewidth=2)
ax.add_patch(phase4)
ax.text(2.5, 2.6, 'Phase 4: Dataset Construction', 
        ha='center', va='center', fontsize=10, fontweight='bold', color=color_text)
ax.text(2.5, 2.2, '• Multi-source Integration  • Edge Case Enrichment', 
        ha='center', va='center', fontsize=8, color=color_text)
ax.text(2.5, 1.9, '• SOTIF Labeling  • Quality Assurance',
        ha='center', va='center', fontsize=8, color=color_text)

# Arrow 4
arrow4 = FancyArrowPatch((2.5, 1.8), (2.5, 1.1),
                        arrowstyle='->', mutation_scale=20,
                        linewidth=2, color=color_arrow)
ax.add_patch(arrow4)

# Phase 5: Coverage Validation
phase5 = FancyBboxPatch((0.5, -0.1), 4, 1.2, boxstyle="round,pad=0.1",
                        facecolor=color_phase, edgecolor='black', linewidth=2)
ax.add_patch(phase5)
ax.text(2.5, 0.7, 'Phase 5: Coverage Validation', 
        ha='center', va='center', fontsize=10, fontweight='bold', color=color_text)
ax.text(2.5, 0.3, '• SSCR  • TCD  • ECDI  • OBC', 
        ha='center', va='center', fontsize=8, color=color_text)
ax.text(2.5, 0.0, '• Iterative Refinement  • Gap Analysis',
        ha='center', va='center', fontsize=8, color=color_text)

# Feedback loop arrow
arrow_feedback = FancyArrowPatch((4.5, 0.5), (6.5, 0.5),
                                arrowstyle='->', mutation_scale=15,
                                linewidth=1.5, color=color_arrow, linestyle='dashed')
ax.add_patch(arrow_feedback)
arrow_feedback2 = FancyArrowPatch((6.5, 0.5), (6.5, 8.1),
                                 arrowstyle='->', mutation_scale=15,
                                 linewidth=1.5, color=color_arrow, linestyle='dashed')
ax.add_patch(arrow_feedback2)
arrow_feedback3 = FancyArrowPatch((6.5, 8.1), (4.5, 8.1),
                                 arrowstyle='->', mutation_scale=15,
                                 linewidth=1.5, color=color_arrow, linestyle='dashed')
ax.add_patch(arrow_feedback3)
ax.text(6.8, 4.3, 'Iterative Refinement Loop', ha='left', va='center', 
        fontsize=8, fontweight='bold', color=color_arrow)

# Right side: Key Outputs
outputs_box = FancyBboxPatch((5.5, 5.6), 4, 3.2, boxstyle="round,pad=0.1",
                            facecolor=color_detail, edgecolor='black', linewidth=1.5)
ax.add_patch(outputs_box)
ax.text(7.5, 8.5, 'Key Framework Outputs', ha='center', va='top', 
        fontsize=10, fontweight='bold')
ax.text(5.7, 8.0, '✓ SOTIF Coverage Metrics', ha='left', va='top', fontsize=8)
ax.text(5.7, 7.6, '   • SSCR (Scenario Coverage)', ha='left', va='top', fontsize=7)
ax.text(5.7, 7.3, '   • TCD (Trigger Condition Density)', ha='left', va='top', fontsize=7)
ax.text(5.7, 7.0, '   • ECDI (Edge Case Diversity)', ha='left', va='top', fontsize=7)
ax.text(5.7, 6.7, '   • OBC (ODD Boundary Coverage)', ha='left', va='top', fontsize=7)
ax.text(5.7, 6.3, '✓ Labeled Dataset (Nominal/Unknown)', ha='left', va='top', fontsize=8)
ax.text(5.7, 5.9, '✓ Traceability Matrix', ha='left', va='top', fontsize=8)

# Right side: Applications
apps_box = FancyBboxPatch((5.5, 1.8), 4, 3.2, boxstyle="round,pad=0.1",
                         facecolor=color_detail, edgecolor='black', linewidth=1.5)
ax.add_patch(apps_box)
ax.text(7.5, 4.7, 'Applications', ha='center', va='top', 
        fontsize=10, fontweight='bold')
ax.text(5.7, 4.2, '• Anomaly Detection Training', ha='left', va='top', fontsize=8)
ax.text(5.7, 3.8, '• Perception Model Validation', ha='left', va='top', fontsize=8)
ax.text(5.7, 3.4, '• Safety Argumentation', ha='left', va='top', fontsize=8)
ax.text(5.7, 3.0, '• V&V Test Case Generation', ha='left', va='top', fontsize=8)
ax.text(5.7, 2.6, '• ODD Compliance Verification', ha='left', va='top', fontsize=8)
ax.text(5.7, 2.2, '• ISO 21448 Documentation', ha='left', va='top', fontsize=8)

# Save figure
plt.tight_layout()
fig_path = PROJECT_ROOT / 'figures/fig_framework.png'
fig_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(fig_path, dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print(f"✓ Framework diagram created: {fig_path}")
print(f"  Size: 10x8 inches at 300 DPI")
print(f"  Format: PNG with transparent background")
print("\nTo use in LaTeX paper, add:")
print("\\begin{figure}[htbp]")
print("\\centering")
print("\\includegraphics[width=0.9\\textwidth]{figures/fig_framework.png}")
print("\\caption{SOTIF-aware dataset curation framework showing five phases...")
print("\\label{fig:framework}")
print("\\end{figure}")
