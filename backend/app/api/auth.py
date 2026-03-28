from fastapi import APIRouter, HTTPException, status, Body, Request
from app.schemas.auth import (
    UserSignupRequest, UserLoginRequest, UserLoginResponse,
    PasswordResetRequest, OTPRequest, OTPResendRequest,
    MessageResponse, DeleteAccountRequest, ChangePasswordRequest
)
from app.services.auth_service import auth_service
from app.middleware.rate_limiter import limiter

router = APIRouter()

@router.post("/register", response_model=MessageResponse)
@limiter.limit("30/minute")  # Rate limit: 30 registrations per minute per IP
def register(request: Request, user_data: UserSignupRequest):
    """Register a new user (sends OTP for verification)"""
    try:
        result = auth_service.register_user(user_data)
        return MessageResponse(message=result["message"])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Registration failed: {str(e)}"
        )

@router.post("/verify-otp", response_model=UserLoginResponse)
@limiter.limit("50/minute")  # Rate limit: 50 OTP verifications per minute per IP
def verify_otp(request: Request, otp_data: OTPRequest):
    """Verify OTP and complete registration"""
    try:
        return auth_service.verify_otp_and_complete_registration(
            otp_data.email, otp_data.otp
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OTP verification failed: {str(e)}"
        )

@router.post("/resend-otp", response_model=MessageResponse)
@limiter.limit("20/minute")  # Rate limit: 20 OTP resends per minute per IP
def resend_otp(request: Request, resend_data: OTPResendRequest):
    """Resend OTP for email verification"""
    try:
        result = auth_service.resend_otp(resend_data.email)
        return MessageResponse(message=result["message"])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resend OTP failed: {str(e)}"
        )

@router.post("/login", response_model=UserLoginResponse)
@limiter.limit("60/minute")  # Rate limit: 60 login attempts per minute per IP
def login(request: Request, login_data: UserLoginRequest):
    """Authenticate user and return access token"""
    try:
        return auth_service.login_user(login_data)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Login failed: {str(e)}"
        )

@router.post("/forgot-password", response_model=MessageResponse)
@limiter.limit("30/minute")  # Rate limit: 30 password reset requests per minute per IP
def forgot_password(request: Request, reset_data: PasswordResetRequest):
    """Request password reset (sends OTP)"""
    try:
        result = auth_service.request_password_reset(reset_data)
        return MessageResponse(message=result["message"])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Password reset request failed: {str(e)}"
        )

@router.post("/reset-password", response_model=MessageResponse)
@limiter.limit("30/minute")  # Rate limit: 30 password resets per minute per IP
def reset_password(
    request: Request,
    email: str = Body(...),
    otp: str = Body(...),
    new_password: str = Body(...)
):
    """Reset password using OTP"""
    try:
        result = auth_service.reset_password_with_otp(email, otp, new_password)
        return MessageResponse(message=result["message"])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Password reset failed: {str(e)}"
        )

@router.post("/change-password", response_model=MessageResponse)
@limiter.limit("30/minute")  # Rate limit: 30 password changes per minute per IP
def change_password(request: Request, change_request: ChangePasswordRequest):
    """Change password while logged in"""
    try:
        from app.database.repositories import user_repository
        from app.core.security import verify_password, hash_password
        
        # Get user from database
        user = user_repository.get_user_by_email(change_request.email)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or current password"
            )
        
        # Verify current password
        if not verify_password(change_request.current_password, user["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or current password"
            )
        
        # Check if account is active
        user_status = user.get("status", "active")
        if user_status != "active":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Account is not active"
            )
        
        # Hash new password
        new_password_hash = hash_password(change_request.new_password)
        
        # Update password in database
        success = user_repository.update_user_password(user["_id"], new_password_hash)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to update password. Please try again."
            )
        
        return MessageResponse(
            message="Password changed successfully",
            success=True
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Password change failed: {str(e)}"
        )

@router.post("/delete-account", response_model=MessageResponse)
@limiter.limit("10/minute")  # Rate limit: 10 account deletions per minute per IP
def delete_account(request: Request, delete_request: DeleteAccountRequest):
    """Delete user account"""
    try:
        # Validate confirmation text
        if delete_request.confirmation.lower() != "delete my account":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please type exactly 'delete my account' to confirm deletion"
            )
        
        from app.database.repositories import user_repository
        from app.core.security import verify_password
        
        # Get user from database
        user = user_repository.get_user_by_email(delete_request.email)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password"
            )
        
        # Verify password
        if not verify_password(delete_request.password, user["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password"
            )
        
        # Check if account is already deleted
        user_status = user.get("status", "active")
        if user_status == "deleted":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Account is already deleted"
            )
        
        # Soft delete the user
        success = user_repository.delete_user(user["_id"])
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to delete account. Please try again."
            )
        
        return MessageResponse(
            message="Account deleted successfully. We're sorry to see you go!",
            success=True
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Account deletion failed: {str(e)}"
        )