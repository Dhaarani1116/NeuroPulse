import json
import hashlib
import os
from datetime import datetime

# User database file
USER_DB_FILE = "users.json"

def load_users():
    """Load users from JSON file"""
    if os.path.exists(USER_DB_FILE):
        with open(USER_DB_FILE, "r") as f:
            return json.load(f)
    return {}

def save_users(users):
    """Save users to JSON file"""
    with open(USER_DB_FILE, "w") as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, email, password):
    """
    Register a new user
    
    Returns:
        tuple: (success_bool, message_str)
    """
    users = load_users()
    
    # Check if username already exists
    if username in users:
        return False, "Username already exists!"
    
    # Check if email already exists
    for user_data in users.values():
        if user_data.get("email") == email:
            return False, "Email already registered!"
    
    # Validate inputs
    if len(username) < 3:
        return False, "Username must be at least 3 characters!"
    
    if len(password) < 6:
        return False, "Password must be at least 6 characters!"
    
    if "@" not in email or "." not in email:
        return False, "Please enter a valid email!"
    
    # Create new user
    users[username] = {
        "email": email,
        "password_hash": hash_password(password),
        "created_at": datetime.now().isoformat(),
        "last_login": None
    }
    
    save_users(users)
    return True, "Registration successful!"

def login_user(username, password):
    """
    Authenticate user
    
    Returns:
        tuple: (success_bool, message_str, user_data_dict)
    """
    users = load_users()
    
    if username not in users:
        return False, "Username not found!", None
    
    user_data = users[username]
    password_hash = hash_password(password)
    
    if user_data["password_hash"] != password_hash:
        return False, "Incorrect password!", None
    
    # Update last login
    users[username]["last_login"] = datetime.now().isoformat()
    save_users(users)
    
    return True, "Login successful!", user_data

def get_user_stats():
    """Get statistics about registered users"""
    users = load_users()
    return {
        "total_users": len(users),
        "usernames": list(users.keys())
    }

def change_password(username, old_password, new_password):
    """Change user password"""
    users = load_users()
    
    if username not in users:
        return False, "User not found!"
    
    # Verify old password
    old_hash = hash_password(old_password)
    if users[username]["password_hash"] != old_hash:
        return False, "Old password is incorrect!"
    
    # Validate new password
    if len(new_password) < 6:
        return False, "New password must be at least 6 characters!"
    
    # Update password
    users[username]["password_hash"] = hash_password(new_password)
    save_users(users)
    
    return True, "Password changed successfully!"

def delete_account(username, password):
    """Delete user account"""
    users = load_users()
    
    if username not in users:
        return False, "User not found!"
    
    # Verify password
    password_hash = hash_password(password)
    if users[username]["password_hash"] != password_hash:
        return False, "Password is incorrect!"
    
    # Delete user
    del users[username]
    save_users(users)
    
    return True, "Account deleted successfully!"
