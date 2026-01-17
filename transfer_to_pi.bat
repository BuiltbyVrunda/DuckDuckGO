@echo off
echo Transferring file to Raspberry Pi...
echo.
echo When prompted for password, type: raspberry
echo (You won't see characters as you type - this is normal)
echo.
scp -o StrictHostKeyChecking=no C:/Users/Vrunda/vehicle-collision-prediction/rc_car_collision_system.py admin@192.168.1.103:~/
echo.
echo Transfer complete!
pause
