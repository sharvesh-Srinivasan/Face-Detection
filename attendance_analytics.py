"""
attendance_analytics.py

Enhanced Smart Attendance Analytics System
Generates comprehensive attendance insights including:
 - Top 3 latecomers analysis
 - Attendance trends by weekday  
 - Average attendance statistics
 - Professional PDF reports
 - Interactive visualizations

Features:
 - Latecomer detection (arrivals after 9:00 AM)
 - Weekly attendance patterns
 - Monthly trending analysis
 - Automated PDF report generation
 - Smart insights and recommendations

Usage:
    python attendance_analytics.py --attendance-dir Attendance --generate-pdf
"""

import argparse
import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Try to import reportlab for PDF generation
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    PDF_AVAILABLE = True
except ImportError:
    print("📝 Note: Install 'reportlab' for PDF report generation: pip install reportlab")
    PDF_AVAILABLE = False


def read_student_list(student_file='studentDetails.csv'):
    """Read the list of all registered students from the master file"""
    try:
        if os.path.exists(student_file):
            students_df = pd.read_csv(student_file)
            # Remove empty rows
            students_df = students_df.dropna(subset=['Name'])
            
            # Combine ID and Name to match attendance format (e.g., "Sharvesh_126")
            if 'ID' in students_df.columns and 'Name' in students_df.columns:
                # Clean up ID and Name columns
                students_df['ID'] = students_df['ID'].astype(str).str.strip()
                students_df['Name'] = students_df['Name'].astype(str).str.strip()
                
                # Remove rows with empty names or IDs
                students_df = students_df[(students_df['Name'] != '') & (students_df['ID'] != '')]
                
                students_df['FullName'] = students_df['Name'].astype(str) + '_' + students_df['ID'].astype(str)
                return students_df['FullName'].tolist()
            elif 'Name' in students_df.columns:
                students_df['Name'] = students_df['Name'].astype(str).str.strip()
                students_df = students_df[students_df['Name'] != '']
                return students_df['Name'].tolist()
        return []
    except Exception as e:
        print(f'Warning: Could not read student list: {e}')
        return []


def read_attendance_files(attendance_dir, student_file='studentDetails.csv'):
    """Enhanced attendance file reader with better data parsing and absent student tracking"""
    pattern = os.path.join(attendance_dir, '*.csv')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f'No CSV files found in {attendance_dir}')
    
    # Get list of all registered students
    all_students = read_student_list(student_file)
    print(f"📋 Total registered students: {len(all_students)}")
    if all_students:
        print(f"   Students: {', '.join(all_students)}")
    
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
            # Skip empty dataframes
            if df.empty or len(df) == 0:
                continue
                
            df['__source_file'] = os.path.basename(f)
            
            # Parse datetime properly
            if 'Time' in df.columns and 'Date' in df.columns:
                # Remove any empty rows
                df = df.dropna(subset=['Name', 'Date', 'Time'])
                
                df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
                df['weekday'] = df['datetime'].dt.day_name()
                df['hour'] = df['datetime'].dt.hour
                df['minute'] = df['datetime'].dt.minute
                
                # Extract unique date for this file
                file_date = df['Date'].iloc[0] if len(df) > 0 else None
                
                # Add absent students for this date
                if file_date and all_students:
                    present_students = df['Name'].unique()
                    absent_students = [s for s in all_students if s not in present_students]
                    
                    if absent_students:
                        # Create rows for absent students
                        absent_df = pd.DataFrame({
                            'Name': absent_students,
                            'Date': file_date,
                            'Time': 'Absent',
                            'datetime': pd.NaT,
                            'weekday': pd.to_datetime(file_date).day_name(),
                            'hour': np.nan,
                            'minute': np.nan,
                            '__source_file': os.path.basename(f),
                            'status': 'Absent'
                        })
                        
                        # Mark present students with initial status
                        df['status'] = 'Present'
                        
                        # Combine present and absent
                        df = pd.concat([df, absent_df], ignore_index=True)
            
            frames.append(df)
        except Exception as e:
            print(f'⚠️ Warning: failed to read {f}: {e}')
    
    if not frames:
        raise ValueError('No readable CSV attendance files found')
    
    combined_df = pd.concat(frames, ignore_index=True)
    
    # Mark late arrivals (after 9 AM) as "Late" instead of just "Present"
    if 'hour' in combined_df.columns and 'status' in combined_df.columns:
        late_mask = (combined_df['hour'] >= 9) & (combined_df['status'] == 'Present')
        combined_df.loc[late_mask, 'status'] = 'Late'
        
        # On-time arrivals (before 9 AM)
        ontime_mask = (combined_df['hour'] < 9) & (combined_df['status'] == 'Present')
        combined_df.loc[ontime_mask, 'status'] = 'On-Time'
    
    return combined_df


def analyze_latecomers(df, late_threshold_hour=9, late_threshold_minute=0):
    """Analyze top 3 latecomers this month - students arriving after 9 AM are marked as LATE"""
    try:
        print("⏰ Analyzing latecomers (arrivals after 9:00 AM)...")
    except UnicodeEncodeError:
        print("Analyzing latecomers (arrivals after 9:00 AM)...")
    
    # Filter for current month and only students who actually showed up
    current_month = datetime.now().month
    current_year = datetime.now().year
    
    # Remove absent students for this analysis
    attended_df = df[df['status'].notna() & (df['status'] != 'Absent')].copy()
    
    monthly_df = attended_df[
        (attended_df['datetime'].dt.month == current_month) & 
        (attended_df['datetime'].dt.year == current_year)
    ].copy()
    
    if monthly_df.empty:
        print("📊 No attendance data for current month")
        return pd.DataFrame(), {}
    
    # Define late threshold (default: 9:00 AM)
    late_time = late_threshold_hour * 60 + late_threshold_minute
    monthly_df['arrival_minutes'] = monthly_df['hour'] * 60 + monthly_df['minute']
    monthly_df['is_late'] = monthly_df['arrival_minutes'] > late_time
    monthly_df['late_minutes'] = (monthly_df['arrival_minutes'] - late_time).clip(lower=0)
    
    # Aggregate lateness by student
    latecomer_stats = monthly_df.groupby('Name').agg({
        'is_late': 'sum',  # Number of late days
        'late_minutes': ['mean', 'sum'],  # Average and total late minutes
        'Date': 'nunique'  # Total attendance days (unique dates)
    }).round(2)
    
    latecomer_stats.columns = ['late_days', 'avg_late_minutes', 'total_late_minutes', 'total_days']
    latecomer_stats['late_percentage'] = (latecomer_stats['late_days'] / latecomer_stats['total_days'] * 100).round(1)
    
    # Sort by number of late days first, then by total late minutes
    top_latecomers = latecomer_stats[latecomer_stats['late_days'] > 0].sort_values(
        by=['late_days', 'total_late_minutes'], ascending=False
    ).head(3)
    
    # Summary statistics
    late_stats = {
        'total_students': len(monthly_df['Name'].unique()),
        'students_with_late_arrivals': len(latecomer_stats[latecomer_stats['late_days'] > 0]),
        'average_late_percentage': latecomer_stats['late_percentage'].mean() if not latecomer_stats.empty else 0,
        'worst_late_day': monthly_df[monthly_df['is_late']]['late_minutes'].max() if any(monthly_df['is_late']) else 0
    }
    
    print(f"   ✓ Found {late_stats['students_with_late_arrivals']} students with late arrivals")
    
    return top_latecomers, late_stats


def analyze_weekday_trends(df):
    """Analyze attendance trends by weekday"""
    try:
        print("Analyzing weekday attendance trends...")
    except UnicodeEncodeError:
        print("Analyzing weekday attendance trends...")
    
    if 'weekday' not in df.columns:
        print("Weekday data not available")
        return pd.DataFrame(), {}
    
    # Group by weekday and calculate statistics
    weekday_stats = df.groupby('weekday').agg({
        'Name': ['count', 'nunique'],  # Total attendance and unique students
        'datetime': 'count'
    }).round(2)
    
    # Flatten column names
    weekday_stats.columns = ['total_attendance', 'unique_students', 'total_records']
    
    # Calculate attendance rate (unique students per day)
    weekday_stats['avg_attendance_rate'] = (weekday_stats['unique_students'] / weekday_stats['total_records'] * 100).round(1)
    
    # Order by weekday (Monday first)
    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_stats = weekday_stats.reindex([day for day in weekday_order if day in weekday_stats.index])
    
    # Summary insights
    weekday_insights = {
        'best_attendance_day': weekday_stats['unique_students'].idxmax(),
        'worst_attendance_day': weekday_stats['unique_students'].idxmin(),
        'best_attendance_count': weekday_stats['unique_students'].max(),
        'worst_attendance_count': weekday_stats['unique_students'].min(),
        'total_weekdays_analyzed': len(weekday_stats)
    }
    
    return weekday_stats, weekday_insights


def calculate_attendance_averages(df):
    """Calculate various attendance averages and statistics including absences"""
    try:
        print("📊 Calculating attendance averages...")
    except UnicodeEncodeError:
        print("Calculating attendance averages...")
    
    # Get all students (including those marked absent)
    total_registered_students = df['Name'].nunique()
    unique_dates = df['Date'].nunique() if 'Date' in df.columns else 1
    
    # Separate by status
    present_df = df[df['status'].isin(['Present', 'On-Time', 'Late'])]
    absent_df = df[df['status'] == 'Absent']
    late_df = df[df['status'] == 'Late']
    ontime_df = df[df['status'] == 'On-Time']
    
    total_attendance_records = len(present_df)
    total_absences = len(absent_df)
    total_late_arrivals = len(late_df)
    total_ontime_arrivals = len(ontime_df)
    
    # Daily statistics (only count students who showed up)
    if 'Date' in df.columns:
        daily_present = present_df.groupby('Date')['Name'].nunique()
        daily_absent = absent_df.groupby('Date')['Name'].nunique()
        daily_late = late_df.groupby('Date')['Name'].nunique()
        
        avg_daily_present = daily_present.mean()
        avg_daily_absent = daily_absent.mean() if not daily_absent.empty else 0
        avg_daily_late = daily_late.mean() if not daily_late.empty else 0
        
        peak_date = daily_present.idxmax() if not daily_present.empty else "N/A"
        peak_count = daily_present.max() if not daily_present.empty else 0
        low_date = daily_present.idxmin() if not daily_present.empty else "N/A"
        low_count = daily_present.min() if not daily_present.empty else 0
    else:
        avg_daily_present = total_registered_students
        avg_daily_absent = 0
        avg_daily_late = 0
        peak_date = "N/A"
        peak_count = total_registered_students
        low_date = "N/A"
        low_count = total_registered_students
    
    # Student attendance frequency (how many days each student attended)
    student_present_days = present_df.groupby('Name')['Date'].nunique() if 'Date' in present_df.columns else present_df.groupby('Name').size()
    avg_student_attendance = student_present_days.mean()
    
    # Attendance consistency (percentage of days attended out of total tracked days)
    attendance_consistency = (student_present_days / unique_dates * 100).round(1)
    highly_regular_students = len(attendance_consistency[attendance_consistency >= 80])
    poor_attendance_students = len(attendance_consistency[attendance_consistency < 50])
    
    # Overall attendance rate (present students / total registered)
    overall_attendance_rate = (avg_daily_present / total_registered_students * 100) if total_registered_students > 0 else 0
    
    # Late arrival rate (late / present)
    late_arrival_rate = (total_late_arrivals / total_attendance_records * 100) if total_attendance_records > 0 else 0
    
    averages_stats = {
        'total_unique_students': total_registered_students,
        'total_attendance_records': total_attendance_records,
        'total_absences': total_absences,
        'total_late_arrivals': total_late_arrivals,
        'total_ontime_arrivals': total_ontime_arrivals,
        'unique_dates': unique_dates,
        'avg_daily_attendance': round(avg_daily_present, 1),
        'avg_daily_absent': round(avg_daily_absent, 1),
        'avg_daily_late': round(avg_daily_late, 1),
        'avg_student_attendance': round(avg_student_attendance, 1),
        'peak_attendance_date': peak_date,
        'peak_attendance_count': int(peak_count) if not pd.isna(peak_count) else 0,
        'low_attendance_date': low_date,
        'low_attendance_count': int(low_count) if not pd.isna(low_count) else 0,
        'highly_regular_students': highly_regular_students,
        'poor_attendance_students': poor_attendance_students,
        'attendance_rate_percentage': round(overall_attendance_rate, 1),
        'late_arrival_rate': round(late_arrival_rate, 1)
    }
    
    print(f"   ✓ Attendance Rate: {averages_stats['attendance_rate_percentage']}%")
    print(f"   ✓ Late Arrival Rate: {averages_stats['late_arrival_rate']}%")
    
    return averages_stats, attendance_consistency


def create_advanced_visualizations(df, latecomers_df, weekday_stats, output_dir):
    """Create comprehensive visualizations for all analytics"""
    try:
        print("Creating advanced visualizations...")
    except UnicodeEncodeError:
        print("Creating advanced visualizations...")
    
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set modern style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Top Latecomers Chart
    if not latecomers_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Late days chart
        latecomers_df['late_days'].plot(kind='bar', ax=ax1, color='#BF616A')
        ax1.set_title('Top 3 Latecomers - Late Days Count', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Student Name')
        ax1.set_ylabel('Number of Late Days')
        ax1.tick_params(axis='x', rotation=45)
        
        # Average late minutes chart
        latecomers_df['avg_late_minutes'].plot(kind='bar', ax=ax2, color='#EBCB8B')
        ax2.set_title('Average Late Minutes per Student', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Student Name')
        ax2.set_ylabel('Average Late Minutes')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        latecomers_plot = os.path.join(plots_dir, 'top_latecomers_analysis.png')
        plt.savefig(latecomers_plot, dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Weekday Attendance Trends
    if not weekday_stats.empty:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Daily attendance counts
        weekday_stats['unique_students'].plot(kind='bar', ax=ax1, color='#5E81AC')
        ax1.set_title('Attendance Trends by Weekday', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Day of Week')
        ax1.set_ylabel('Average Unique Students')
        ax1.tick_params(axis='x', rotation=45)
        
        # Attendance rate line chart
        weekday_stats['avg_attendance_rate'].plot(kind='line', ax=ax2, marker='o', color='#A3BE8C', linewidth=3)
        ax2.set_title('Attendance Rate Trends Throughout Week', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Day of Week')
        ax2.set_ylabel('Attendance Rate (%)')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        weekday_plot = os.path.join(plots_dir, 'weekday_attendance_trends.png')
        plt.savefig(weekday_plot, dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Overall Attendance Heatmap
    if 'datetime' in df.columns:
        # Create date vs student heatmap
        pivot_data = df.pivot_table(
            index='Name', 
            columns=df['datetime'].dt.date, 
            values='datetime', 
            aggfunc='count', 
            fill_value=0
        )
        
        if not pivot_data.empty and len(pivot_data.columns) > 1:
            plt.figure(figsize=(15, 8))
            sns.heatmap(
                pivot_data, 
                cmap='RdYlGn', 
                cbar_kws={'label': 'Attendance (1=Present, 0=Absent)'},
                linewidths=0.5
            )
            plt.title('Student Attendance Heatmap', fontsize=16, fontweight='bold')
            plt.xlabel('Date')
            plt.ylabel('Student Name')
            plt.xticks(rotation=45)
            plt.yticks(rotation=0)
            plt.tight_layout()
            heatmap_plot = os.path.join(plots_dir, 'attendance_heatmap.png')
            plt.savefig(heatmap_plot, dpi=300, bbox_inches='tight')
            plt.close()
    
    # 4. Time Distribution Analysis
    if 'hour' in df.columns:
        plt.figure(figsize=(12, 6))
        df['hour'].hist(bins=range(7, 19), alpha=0.7, color='#8FBCBB', edgecolor='black')
        plt.title('Attendance Time Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Hour of Day')
        plt.ylabel('Number of Students')
        plt.grid(True, alpha=0.3)
        plt.xticks(range(7, 19))
        
        # Add vertical line for late threshold (9 AM)
        plt.axvline(x=9, color='red', linestyle='--', linewidth=2, label='Late Threshold (9:00 AM)')
        plt.legend()
        
        time_dist_plot = os.path.join(plots_dir, 'attendance_time_distribution.png')
        plt.savefig(time_dist_plot, dpi=300, bbox_inches='tight')
        plt.close()
    
    try:
        print(f"Advanced visualizations saved to: {plots_dir}")
    except UnicodeEncodeError:
        print(f"Advanced visualizations saved to: {plots_dir}")
    return plots_dir
def generate_pdf_report(df, latecomers_df, late_stats, weekday_stats, weekday_insights, 
                        averages_stats, plots_dir, output_dir):
    """Generate comprehensive PDF report with all analytics"""
    if not PDF_AVAILABLE:
        try:
            print("PDF generation requires reportlab. Creating text report instead...")
        except UnicodeEncodeError:
            print("PDF generation requires reportlab. Creating text report instead...")
        return generate_text_report(df, latecomers_df, late_stats, weekday_stats, 
                                  weekday_insights, averages_stats, output_dir)
    
    try:
        print("Generating comprehensive PDF report...")
    except UnicodeEncodeError:
        print("Generating comprehensive PDF report...")
    
    # Create PDF document
    report_path = os.path.join(output_dir, f'Smart_Attendance_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf')
    doc = SimpleDocTemplate(report_path, pagesize=A4)
    story = []
    
    # Get styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=24,
        spaceAfter=30,
        alignment=TA_CENTER,
        textColor=colors.darkblue
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.darkblue
    )
    
    # Title Page
    story.append(Paragraph("🎓 Smart Attendance Analytics Report", title_style))
    story.append(Spacer(1, 20))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", styles['Normal']))
    story.append(Spacer(1, 30))
    
    # Executive Summary
    story.append(Paragraph("📊 Executive Summary", heading_style))
    
    summary_data = [
        ['Metric', 'Value'],
        ['Total Registered Students', str(averages_stats['total_unique_students'])],
        ['Total Present Records', str(averages_stats['total_attendance_records'])],
        ['Total Absences', str(averages_stats['total_absences'])],
        ['Total Late Arrivals (after 9 AM)', str(averages_stats['total_late_arrivals'])],
        ['Total On-Time Arrivals', str(averages_stats['total_ontime_arrivals'])],
        ['Average Daily Attendance', f"{averages_stats['avg_daily_attendance']:.1f}"],
        ['Overall Attendance Rate', f"{averages_stats['attendance_rate_percentage']:.1f}%"],
        ['Late Arrival Rate', f"{averages_stats['late_arrival_rate']:.1f}%"],
        ['Students with Late Arrivals', str(late_stats.get('students_with_late_arrivals', 0))],
        ['Peak Attendance Date', str(averages_stats['peak_attendance_date'])],
        ['Best Attendance Day', weekday_insights.get('best_attendance_day', 'N/A')],
        ['Students with Good Attendance (≥80%)', str(averages_stats['highly_regular_students'])],
        ['Students with Poor Attendance (<50%)', str(averages_stats['poor_attendance_students'])]
    ]
    
    summary_table = Table(summary_data, colWidths=[3*inch, 2*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    story.append(summary_table)
    story.append(Spacer(1, 30))
    
    # Top Latecomers Analysis
    story.append(Paragraph("⏰ Top 3 Latecomers Analysis", heading_style))
    
    if not latecomers_df.empty:
        latecomer_data = [['Rank', 'Student Name', 'Late Days', 'Avg Late Minutes', 'Late %']]
        for i, (name, row) in enumerate(latecomers_df.head(3).iterrows(), 1):
            latecomer_data.append([
                str(i),
                name,
                str(int(row['late_days'])),
                f"{row['avg_late_minutes']:.1f}",
                f"{row['late_percentage']:.1f}%"
            ])
        
        latecomer_table = Table(latecomer_data, colWidths=[0.8*inch, 2*inch, 1*inch, 1.2*inch, 1*inch])
        latecomer_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.red),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightcoral),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(latecomer_table)
        
        # Add latecomer insights
        story.append(Spacer(1, 12))
        insight_text = f"📈 <b>Key Insights:</b> {late_stats['students_with_late_arrivals']} out of {late_stats['total_students']} students have late arrivals. Average lateness rate: {late_stats.get('average_late_percentage', 0):.1f}%"
        story.append(Paragraph(insight_text, styles['Normal']))
    else:
        story.append(Paragraph("✅ Excellent! No students identified as frequent latecomers.", styles['Normal']))
    
    story.append(PageBreak())
    
    # Weekday Trends Analysis  
    story.append(Paragraph("📅 Weekday Attendance Trends", heading_style))
    
    if not weekday_stats.empty:
        weekday_data = [['Day', 'Unique Students', 'Total Attendance', 'Attendance Rate']]
        for day, row in weekday_stats.iterrows():
            weekday_data.append([
                day,
                str(int(row['unique_students'])),
                str(int(row['total_attendance'])),
                f"{row['avg_attendance_rate']:.1f}%"
            ])
        
        weekday_table = Table(weekday_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 1.5*inch])
        weekday_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.blue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(weekday_table)
        
        # Add weekday insights
        story.append(Spacer(1, 12))
        best_day = weekday_insights.get('best_attendance_day', 'N/A')
        worst_day = weekday_insights.get('worst_attendance_day', 'N/A')
        insight_text = f"📊 <b>Weekly Patterns:</b> Best attendance on {best_day} ({weekday_insights.get('best_attendance_count', 0)} students), lowest on {worst_day} ({weekday_insights.get('worst_attendance_count', 0)} students)."
        story.append(Paragraph(insight_text, styles['Normal']))
    
    # Add Student Status Summary
    story.append(PageBreak())
    story.append(Paragraph("👥 Individual Student Status", heading_style))
    
    # Create detailed student breakdown
    if 'status' in df.columns and 'Date' in df.columns:
        student_summary = df.groupby(['Name', 'status']).size().unstack(fill_value=0)
        
        student_data = [['Student Name', 'On-Time', 'Late', 'Absent', 'Attendance %']]
        for name in student_summary.index:
            ontime = student_summary.loc[name].get('On-Time', 0)
            late = student_summary.loc[name].get('Late', 0)
            absent = student_summary.loc[name].get('Absent', 0)
            total_days = df['Date'].nunique()
            present_days = ontime + late
            attendance_pct = (present_days / total_days * 100) if total_days > 0 else 0
            
            student_data.append([
                name,
                str(int(ontime)),
                str(int(late)),
                str(int(absent)),
                f"{attendance_pct:.1f}%"
            ])
        
        student_table = Table(student_data, colWidths=[2*inch, 1*inch, 1*inch, 1*inch, 1.2*inch])
        student_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightsteelblue),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
        ]))
        story.append(student_table)
    
    # Add charts if available
    chart_files = ['top_latecomers_analysis.png', 'weekday_attendance_trends.png', 'attendance_heatmap.png']
    for chart_file in chart_files:
        chart_path = os.path.join(plots_dir, chart_file)
        if os.path.exists(chart_path):
            story.append(Spacer(1, 20))
            story.append(Image(chart_path, width=6*inch, height=3*inch))
    
    # Build PDF
    doc.build(story)
    try:
        print(f"PDF report generated: {report_path}")
    except UnicodeEncodeError:
        print(f"PDF report generated: {report_path}")
    return report_path


def generate_text_report(df, latecomers_df, late_stats, weekday_stats, weekday_insights, averages_stats, output_dir):
    """Generate text report as fallback when PDF is not available"""
    report_path = os.path.join(output_dir, f'Smart_Attendance_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("   SMART ATTENDANCE ANALYTICS REPORT\n")
        f.write("   Students Arriving After 9 AM are Marked as LATE\n")
        f.write("="*60 + "\n\n")
        f.write(f"Generated on: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}\n\n")
        
        # Executive Summary
        f.write("="*60 + "\n")
        f.write("EXECUTIVE SUMMARY\n")
        f.write("="*60 + "\n")
        f.write(f"Total Registered Students:      {averages_stats['total_unique_students']}\n")
        f.write(f"Total Present Records:          {averages_stats['total_attendance_records']}\n")
        f.write(f"Total Absences:                 {averages_stats['total_absences']}\n")
        f.write(f"Total Late Arrivals (>9 AM):    {averages_stats['total_late_arrivals']}\n")
        f.write(f"Total On-Time Arrivals:         {averages_stats['total_ontime_arrivals']}\n")
        f.write(f"Average Daily Attendance:       {averages_stats['avg_daily_attendance']:.1f}\n")
        f.write(f"Overall Attendance Rate:        {averages_stats['attendance_rate_percentage']:.1f}%\n")
        f.write(f"Late Arrival Rate:              {averages_stats['late_arrival_rate']:.1f}%\n")
        f.write(f"Students with Late Arrivals:    {late_stats.get('students_with_late_arrivals', 0)}\n")
        f.write(f"Good Attendance Students (≥80%): {averages_stats['highly_regular_students']}\n")
        f.write(f"Poor Attendance Students (<50%): {averages_stats['poor_attendance_students']}\n\n")
        
        # Top Latecomers
        f.write("="*60 + "\n")
        f.write("TOP 3 LATECOMERS (Arrivals After 9:00 AM)\n")
        f.write("="*60 + "\n")
        if not latecomers_df.empty:
            for i, (name, row) in enumerate(latecomers_df.head(3).iterrows(), 1):
                f.write(f"{i}. {name}\n")
                f.write(f"   • Late Days: {int(row['late_days'])}\n")
                f.write(f"   • Avg Late Minutes: {row['avg_late_minutes']:.1f}\n")
                f.write(f"   • Late Percentage: {row['late_percentage']:.1f}%\n")
                f.write(f"   • Total Days Attended: {int(row['total_days'])}\n\n")
        else:
            f.write("✓ Excellent! No students identified as frequent latecomers.\n")
        f.write("\n")
        
        # Weekday Trends
        f.write("="*60 + "\n")
        f.write("WEEKDAY ATTENDANCE TRENDS\n")
        f.write("="*60 + "\n")
        if not weekday_stats.empty:
            for day, row in weekday_stats.iterrows():
                f.write(f"{day:12s}: {int(row['unique_students'])} students ({row['avg_attendance_rate']:.1f}%)\n")
        f.write("\n")
        
        best_day = weekday_insights.get('best_attendance_day', 'N/A')
        worst_day = weekday_insights.get('worst_attendance_day', 'N/A')
        f.write(f"Best Attendance Day:  {best_day}\n")
        f.write(f"Worst Attendance Day: {worst_day}\n\n")
        
        # Status Breakdown
        if 'status' in df.columns:
            f.write("="*60 + "\n")
            f.write("ATTENDANCE STATUS BREAKDOWN\n")
            f.write("="*60 + "\n")
            status_counts = df['status'].value_counts()
            for status, count in status_counts.items():
                f.write(f"{status:15s}: {count}\n")
            f.write("\n")
        
        # Recommendations
        f.write("="*60 + "\n")
        f.write("RECOMMENDATIONS\n")
        f.write("="*60 + "\n")
        if not latecomers_df.empty:
            f.write("• Consider counseling or policies for students with frequent late arrivals\n")
        if averages_stats['total_absences'] > 0:
            f.write(f"• Follow up with {averages_stats['poor_attendance_students']} students showing poor attendance\n")
        if weekday_insights.get('worst_attendance_day'):
            f.write(f"• Focus improvement efforts on {weekday_insights['worst_attendance_day']}\n")
        if averages_stats['late_arrival_rate'] > 25:
            f.write(f"• High late arrival rate ({averages_stats['late_arrival_rate']:.1f}%) - consider earlier start or incentives\n")
        f.write("• Maintain current attendance tracking system\n")
        f.write("• Continue monitoring and generating regular reports\n")
        f.write("\n" + "="*60 + "\n")
    
    print(f"📄 Text report generated: {report_path}")
    return report_path


def main():
    """Enhanced main function with smart analytics"""
    parser = argparse.ArgumentParser(description='Smart Attendance Analytics with PDF Reporting')
    parser.add_argument('--attendance-dir', default='Attendance', help='Directory containing attendance CSVs')
    parser.add_argument('--student-file', default='studentDetails.csv', help='Path to student details CSV')
    parser.add_argument('--out-dir', default='Attendance', help='Output directory for reports and plots')
    parser.add_argument('--generate-pdf', action='store_true', help='Generate PDF report')
    parser.add_argument('--late-hour', type=int, default=9, help='Hour threshold for late arrival (default: 9)')
    parser.add_argument('--late-minute', type=int, default=0, help='Minute threshold for late arrival (default: 0)')
    args = parser.parse_args()

    # Use safe printing for Windows console
    def safe_print(text):
        """Print text safely, replacing emojis if needed"""
        try:
            print(text)
        except UnicodeEncodeError:
            # Replace emojis with safe characters
            safe_text = text.replace("🎓", "[GRAD]").replace("📖", "[BOOK]").replace("✅", "[OK]")
            safe_text = safe_text.replace("🔍", "[SEARCH]").replace("📊", "[CHART]").replace("📈", "[TREND]")
            safe_text = safe_text.replace("📋", "[LIST]").replace("🎨", "[ART]").replace("📄", "[DOC]")
            safe_text = safe_text.replace("⏰", "[TIME]").replace("📅", "[CAL]").replace("🏆", "[TROPHY]")
            print(safe_text)

    safe_print("Smart Attendance Analytics System")
    safe_print("="*50)
    safe_print("Features:")
    safe_print("  • Tracks On-Time, Late (after 9 AM), and Absent students")
    safe_print("  • Analyzes all registered students from studentDetails.csv")
    safe_print("  • Generates comprehensive PDF reports with insights")
    safe_print("="*50)
    
    try:
        # Read attendance data
        safe_print("\n📖 Reading attendance files...")
        df = read_attendance_files(args.attendance_dir, args.student_file)
        safe_print(f"✓ Loaded {len(df)} attendance records from {df['__source_file'].nunique()} files")
        
        # Show status breakdown
        if 'status' in df.columns:
            status_counts = df['status'].value_counts()
            safe_print("\n📊 Status Breakdown:")
            for status, count in status_counts.items():
                safe_print(f"   • {status}: {count}")
        
        # Run analytics
        safe_print("\n🔍 Running smart analytics...")
        
        # 1. Analyze latecomers
        latecomers_df, late_stats = analyze_latecomers(df, args.late_hour, args.late_minute)
        
        # 2. Analyze weekday trends
        weekday_stats, weekday_insights = analyze_weekday_trends(df)
        
        # 3. Calculate attendance averages
        averages_stats, attendance_consistency = calculate_attendance_averages(df)
        
        # 4. Create visualizations
        plots_dir = create_advanced_visualizations(df, latecomers_df, weekday_stats, args.out_dir)
        
        # 5. Generate reports
        if args.generate_pdf or PDF_AVAILABLE:
            report_path = generate_pdf_report(
                df, latecomers_df, late_stats, weekday_stats, 
                weekday_insights, averages_stats, plots_dir, args.out_dir
            )
        else:
            report_path = generate_text_report(
                df, latecomers_df, late_stats, weekday_stats, 
                weekday_insights, averages_stats, args.out_dir
            )
        
        # Display summary insights
        safe_print("\n" + "="*50)
        safe_print("SMART INSIGHTS SUMMARY")
        safe_print("="*50)
        
        # Overall statistics
        safe_print(f"REGISTERED STUDENTS: {averages_stats['total_unique_students']}")
        safe_print(f"ATTENDANCE RATE: {averages_stats['attendance_rate_percentage']:.1f}%")
        safe_print(f"LATE ARRIVAL RATE: {averages_stats['late_arrival_rate']:.1f}%")
        safe_print("")
        
        # Status breakdown
        safe_print("STATUS BREAKDOWN:")
        safe_print(f"   • On-Time Arrivals: {averages_stats['total_ontime_arrivals']}")
        safe_print(f"   • Late Arrivals (after 9 AM): {averages_stats['total_late_arrivals']}")
        safe_print(f"   • Absences: {averages_stats['total_absences']}")
        safe_print("")
        
        # Latecomers insights
        if not latecomers_df.empty:
            safe_print("TOP 3 LATECOMERS:")
            for i, (name, row) in enumerate(latecomers_df.head(3).iterrows(), 1):
                safe_print(f"   {i}. {name}: {int(row['late_days'])} late days, {row['avg_late_minutes']:.1f} min avg")
        else:
            safe_print("TOP LATECOMERS: No frequent latecomers!")
        safe_print("")
        
        # Weekday insights
        if weekday_insights:
            best_day = weekday_insights.get('best_attendance_day', 'N/A')
            worst_day = weekday_insights.get('worst_attendance_day', 'N/A')
            safe_print(f"BEST ATTENDANCE DAY: {best_day}")
            safe_print(f"WORST ATTENDANCE DAY: {worst_day}")
        safe_print("")
        
        # Regularity insights
        safe_print("ATTENDANCE PATTERNS:")
        safe_print(f"   • Highly Regular (≥80%): {averages_stats['highly_regular_students']} students")
        safe_print(f"   • Poor Attendance (<50%): {averages_stats['poor_attendance_students']} students")
        safe_print(f"   • Daily Average: {averages_stats['avg_daily_attendance']:.1f} students present")
        
        safe_print("\n" + "="*50)
        safe_print(f"Report generated: {report_path}")
        safe_print(f"Visualizations saved: {plots_dir}")
        safe_print("="*50)
        safe_print("\nSmart attendance analytics completed successfully!")
        safe_print("Students arriving after 9 AM are marked as LATE")
        
    except Exception as e:
        safe_print(f"Error running analytics: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
