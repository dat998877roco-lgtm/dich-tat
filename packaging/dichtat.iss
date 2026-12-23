; Bộ cài Dịch Tất (Inno Setup 6.x hoặc 7.x). Dựng bằng tools\build_windows.ps1.
; Cài cho riêng tài khoản đang dùng, không cần quyền admin:
;   %LOCALAPPDATA%\Programs\DichTat
; Gỡ cài chỉ xoá file của app. Key, cài đặt, hồ sơ game, bộ nhớ bản dịch trong
; %USERPROFILE%\.dichtat được giữ lại.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppExe "DichTat.exe"

[Setup]
; AppId cố định: bản mới cài đè lên bản cũ thay vì thành một app khác.
AppId={{8C2D7F43-5B1E-4E7A-9D63-2A4F0B9C1E57}
AppName=Dịch Tất
AppVersion={#AppVersion}
AppVerName=Dịch Tất {#AppVersion}
AppPublisher=Dịch Tất
DefaultDirName={autopf}\DichTat
DefaultGroupName=Dịch Tất
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=DichTat-Setup-{#AppVersion}
SetupIconFile=dichtat.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName=Dịch Tất
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=no

[Languages]
; Giao diện bộ cài tiếng Việt (bản dịch đi kèm trong thư mục packaging).
Name: "vi"; MessagesFile: "Vietnamese.isl"

[Tasks]
Name: "desktopicon"; Description: "Tạo lối tắt Dịch Tất ngoài màn hình nền"; Flags: unchecked
Name: "autostart"; Description: "Tự mở Dịch Tất (thu xuống khay) khi bật máy"; Flags: unchecked

[InstallDelete]
; Xoá thư viện của bản cũ trước khi chép bản mới, tránh sót file không còn dùng.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\DichTat\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Dịch Tất"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\Dịch Tất"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon
Name: "{userstartup}\Dịch Tất"; Filename: "{app}\{#AppExe}"; Parameters: "--tray"; Tasks: autostart

[Run]
Filename: "{app}\{#AppExe}"; Description: "Mở Dịch Tất ngay"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Model OCR tiếng Hàn tải về lúc chạy nằm trong _internal: xoá cùng app.
Type: filesandordirs; Name: "{app}\_internal"

[Code]
// App chạy ngầm dưới khay nên nút X không tắt hẳn: tắt nó trước khi chép đè hoặc gỡ.
procedure StopRunningApp();
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM {#AppExe}', '', SW_HIDE,
    ewWaitUntilTerminated, ResultCode);
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM DichTat-kiemtra.exe', '', SW_HIDE,
    ewWaitUntilTerminated, ResultCode);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopRunningApp();
  Result := '';
end;

function InitializeUninstall(): Boolean;
begin
  StopRunningApp();
  Result := True;
end;
