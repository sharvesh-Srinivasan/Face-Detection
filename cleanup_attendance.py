"""
Attendance Cleanup Utility

This script removes duplicate entries from today's attendance file.
Each student should only have one attendance record per day.
"""

import os
import pandas as pd
from datetime import datetime

def cleanup_todays_attendance():
    """Remove duplicate entries from today's attendance file"""
    today = datetime.now().strftime("%Y-%m-%d")
    attendance_file = f"Attendance/Attendance_{today}.csv"
    
    if not os.path.exists(attendance_file):
        print(f"No attendance file found for today: {attendance_file}")
        return
    
    print(f"Cleaning up attendance file: {attendance_file}")
    
    # Read the CSV
    df = pd.read_csv(attendance_file)
    print(f"Original entries: {len(df)}")
    
    # Show duplicate info
    duplicates = df.groupby('Name').size()
    print("\nDuplicate entries per student:")
    for name, count in duplicates.items():
        print(f"  {name}: {count} entries")
    
    # Keep only the first occurrence of each student (earliest time)
    df_cleaned = df.drop_duplicates(subset=['Name'], keep='first')
    print(f"Cleaned entries: {len(df_cleaned)}")
    
    # Backup original file
    backup_file = attendance_file.replace('.csv', '_backup.csv')
    df.to_csv(backup_file, index=False)
    print(f"Backup created: {backup_file}")
    
    # Save cleaned file
    df_cleaned.to_csv(attendance_file, index=False)
    print(f"Cleaned file saved: {attendance_file}")
    
    print("\n✅ Cleanup completed!")
    print("Each student now has only one attendance record for today.")

if __name__ == "__main__":
    cleanup_todays_attendance()