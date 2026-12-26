
import sqlite3

def create_database():

    conn = sqlite3.connect("database/repairrepeat.db")

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            machine_age REAL,
            previous_repairs INTEGER,
            days_since_last_repair INTEGER,
            failure_frequency INTEGER,
            same_component_replaced INTEGER,
            repair_duration REAL,
            maintenance_quality REAL,
            failure_type TEXT,
            recurrence_probability REAL,
            risk_level TEXT,
            recommendation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

    print("Database created successfully!")

if __name__ == "__main__":
    create_database()