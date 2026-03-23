import argparse
import os
import subprocess
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_python():
    venv_py = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
    if os.path.isfile(venv_py):
        return venv_py
    return sys.executable


def normalize_day(day):
    day = str(day).strip().upper()
    mapping = {
        "MONDAY": "MON",
        "TUESDAY": "TUE",
        "WEDNESDAY": "WED",
        "THURSDAY": "THU",
        "FRIDAY": "FRI",
        "SATURDAY": "SAT",
        "SUNDAY": "SUN",
    }
    return mapping.get(day, day)


def main():
    parser = argparse.ArgumentParser(
        description="Create a Windows Task Scheduler job for weekly ANPR retraining."
    )
    parser.add_argument("--task-name", default="ANPR_Weekly_Retrain")
    parser.add_argument("--day", default="SUN", help="MON/TUE/WED/THU/FRI/SAT/SUN")
    parser.add_argument("--time", default="02:00", help="24h format HH:MM")
    parser.add_argument("--delete", action="store_true", help="Delete task instead of creating")
    args = parser.parse_args()

    task_name = args.task_name
    day = normalize_day(args.day)
    time_str = args.time.strip()

    if args.delete:
        cmd = ["schtasks", "/Delete", "/TN", task_name, "/F"]
        subprocess.run(cmd, check=True)
        print(f"Deleted task: {task_name}")
        return

    reports_dir = os.path.join(BASE_DIR, "training_reports")
    os.makedirs(reports_dir, exist_ok=True)
    log_path = os.path.join(reports_dir, "weekly_task.log")

    py = resolve_python()
    trainer = os.path.join(BASE_DIR, "anpr_weekly_retrain.py")
    run_cmd = (
        f'cmd /c "cd /d ""{BASE_DIR}"" && '
        f'""{py}"" ""{trainer}"" >> ""{log_path}"" 2>&1"'
    )

    cmd = [
        "schtasks",
        "/Create",
        "/TN",
        task_name,
        "/SC",
        "WEEKLY",
        "/D",
        day,
        "/ST",
        time_str,
        "/TR",
        run_cmd,
        "/F",
    ]
    subprocess.run(cmd, check=True)
    print(f"Created task: {task_name}")
    print(f"Schedule: weekly on {day} at {time_str}")
    print(f"Command: {py} {trainer}")
    print(f"Log file: {log_path}")


if __name__ == "__main__":
    main()