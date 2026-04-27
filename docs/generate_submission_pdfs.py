from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]


def styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle(name='TitleDoc', parent=s['Title'], fontName='Helvetica-Bold', fontSize=20, leading=24, textColor=colors.HexColor('#1f3a5f')))
    s.add(ParagraphStyle(name='BodyDoc', parent=s['BodyText'], fontName='Helvetica', fontSize=10, leading=13))
    s.add(ParagraphStyle(name='SectionDoc', parent=s['Heading2'], fontName='Helvetica-Bold', fontSize=12, leading=15, textColor=colors.HexColor('#1f3a5f')))
    return s


def header(story, s, title, subtitle):
    story.append(Paragraph(title, s['TitleDoc']))
    story.append(Paragraph(subtitle, s['BodyDoc']))
    story.append(Spacer(1, 8))


def build_requirements(path: Path):
    s = styles(); story = []
    header(story, s, 'requirements.pdf', 'Dependencies and runtime environment for BugGuardian')
    story.append(Paragraph('Core environment', s['SectionDoc']))
    table = Table([
        ['Item', 'Value'],
        ['Language', 'Python 3.11+'],
        ['Import path', 'Set PYTHONPATH=src before running scripts'],
        ['Package install', 'Install the exact pinned packages from requirements.txt'],
        ['Main libraries', 'joblib, matplotlib, numpy, pandas, PyYAML, reportlab, scikit-learn, scipy'],
    ], colWidths=[44*mm, 114*mm])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#dbe7f5')),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#9fb3c8')),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
        ('RIGHTPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 8))
    story.append(Paragraph('The repository expects the five Lab 1 CSV files under data/raw/ and uses the module path <b>bugguardian</b> for commands such as python -m bugguardian.cli predict.', s['BodyDoc']))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm).build(story)


def build_manual(path: Path):
    s = styles(); story = []
    header(story, s, 'manual.pdf', 'How to use BugGuardian as a coursework artefact')
    for title, body in [
        ('1. Prepare the repository', 'Install dependencies from requirements.txt, set PYTHONPATH=src, and place the five Lab 1 CSV files in data/raw/.'),
        ('2. Regenerate the experiment outputs', 'Run scripts/run_within_comparison.py, scripts/run_cross_project.py, scripts/run_confidence_eval.py, scripts/run_ablation.py, scripts/train_final_model.py, and scripts/make_figures.py, or use scripts/run_all.py.'),
        ('3. Inspect the saved artefacts', 'The main CSV and JSON outputs are written under results/, and the final CLI model is saved as models/saved/final_lr_pipeline.joblib.'),
        ('4. Predict on new issue text', 'Use python -m bugguardian.cli predict with a title, body, saved model path, and threshold. The CLI returns a label, confidence score, routing recommendation, and explanation terms.'),
    ]:
        story.append(Paragraph(title, s['SectionDoc']))
        story.append(Paragraph(body, s['BodyDoc']))
        story.append(Spacer(1, 3))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm).build(story)


def build_replication(path: Path):
    s = styles(); story = []
    header(story, s, 'replication.pdf', 'Exact steps to regenerate BugGuardian results')
    steps = [
        '1. Run python scripts/make_dataset_summary.py.',
        '2. Run python scripts/run_within_comparison.py to regenerate the paired within-project comparison CSVs and the Wilcoxon summary.',
        '3. Run python scripts/run_cross_project.py for leave-one-project-out results.',
        '4. Run python scripts/run_confidence_eval.py for the confidence-threshold outputs.',
        '5. Run python scripts/run_ablation.py for the class-weight ablation.',
        '6. Run python scripts/train_final_model.py to save the final pooled Logistic Regression model and the JSON explanation examples.',
        '7. Run python scripts/make_figures.py to regenerate the charts from the CSV files.',
    ]
    story.append(Paragraph('Replication steps', s['SectionDoc']))
    for step in steps:
        story.append(Paragraph(step, s['BodyDoc']))
    story.append(Spacer(1, 4))
    story.append(Paragraph('Paired-comparison note', s['SectionDoc']))
    story.append(Paragraph('The within-project comparison uses the same 30 random seeds and the same repeated 70/30 stratified splits for both baseline and proposed models. The Wilcoxon signed-rank analysis is computed on macro F1, while positive-class F1 and average precision are also retained in the saved result files.', s['BodyDoc']))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm).build(story)


def main():
    build_requirements(ROOT / 'requirements.pdf')
    build_manual(ROOT / 'manual.pdf')
    build_replication(ROOT / 'replication.pdf')
    print('Generated PDF docs')


if __name__ == '__main__':
    main()
