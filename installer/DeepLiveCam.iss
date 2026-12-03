; Deep-Live-Cam Windows installer (Inno Setup 6.7+). Build with
; installer\build.ps1, which passes AppVersion and PythonDir:
;
;   ISCC /DAppVersion=1.0.0 /DPythonDir=<staged python> DeepLiveCam.iss
;
; What it does:
;   * installs per user (no admin), by default to %LOCALAPPDATA%\Programs\Deep-Live-Cam,
;     because the app writes its settings, face library, logs and models
;     next to itself
;   * ships the program files plus a private Python (runtime\python), then
;     runs installer\setup_runtime.py, which creates venv\, installs the
;     pinned AI libraries (~2.3 GB download), ffmpeg and the models, with
;     progress shown on the Installing page
;   * the same exe is the updater: the app starts it with
;       /SILENT /UPDATE /WAITPID=<pids> /DIR=<app>
;     It waits for those processes to exit, replaces the program files,
;     re-runs setup_runtime.py (quick when nothing changed) and relaunches
;     the app. User data (face_library.json, switch_states.json, models,
;     logs) is never touched by an update.

#ifndef AppVersion
  #error Pass the version: ISCC /DAppVersion=x.y.z (installer\build.ps1 does this)
#endif
#ifndef PythonDir
  #define PythonDir "build\python"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

#define AppName "Deep-Live-Cam"
#define AppPublisher "ftBlackdaddy"
#define AppURL "https://github.com/ftBlackdaddy/Deep-Live"
#define AppExeName "venv\Scripts\pythonw.exe"
#define AppUserModelID "DeepLiveCam.App"
#define SrcRoot ".."

[Setup]
; Never change AppId: it is how updates find the existing install.
AppId={{8F3C2A71-5D4E-4B9A-9C61-2E7D0B4F1A35}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoDescription={#AppName} Setup

PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DirExistsWarning=no
UsePreviousAppDir=yes
UsePreviousTasks=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; venv (~5.5 GB) + models + ffmpeg; Inno adds the size of the files it copies.
ExtraDiskSpaceRequired=7500000000
SetupMutex=DeepLiveCamSetup
; The app's own launcher mutex is checked in [Code] (it waits during updates).
CloseApplications=no
RestartApplications=no

OutputDir={#OutputDir}
OutputBaseFilename=DeepLiveCam-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
SetupIconFile={#SrcRoot}\modules\ui_assets\app.ico
UninstallDisplayIcon={app}\modules\ui_assets\app.ico
UninstallDisplayName={#AppName}
WizardStyle=modern dark
WizardImageFile=assets\wizard-100.png,assets\wizard-150.png,assets\wizard-200.png
WizardSmallImageFile=assets\wizard-small-100.png,assets\wizard-small-150.png,assets\wizard-small-200.png
WizardImageStretch=no
WizardImageBackColor=$140f0d
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
ReadyLabel2a=Click Install to continue. Setup then downloads the AI libraries and models (about 3 GB), which can take a while on a slow connection.
FinishedLabel=Deep-Live-Cam is installed. It checks for updates by itself and offers them when they're out.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; Program folders are replaced as a whole, so files removed in a new version
; don't linger. User data lives elsewhere in {app} and is never listed here.
Type: filesandordirs; Name: "{app}\modules"
Type: filesandordirs; Name: "{app}\locales"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\runtime\python"
Type: filesandordirs; Name: "{app}\__pycache__"

[Files]
Source: "{#SrcRoot}\run.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SrcRoot}\launcher.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SrcRoot}\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SrcRoot}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SrcRoot}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#SrcRoot}\modules\*"; DestDir: "{app}\modules"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SrcRoot}\locales\*"; DestDir: "{app}\locales"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#SrcRoot}\models\instructions.txt"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "setup_runtime.py"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "requirements-windows.txt"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "constraints.txt"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "wheels\*.whl"; DestDir: "{app}\installer\wheels"; Flags: ignoreversion
Source: "{#PythonDir}\*"; DestDir: "{app}\runtime\python"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\modules\ui_assets\app.ico"; AppUserModelID: "{#AppUserModelID}"; Comment: "Real-time face swap"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\modules\ui_assets\app.ico"; AppUserModelID: "{#AppUserModelID}"; Comment: "Real-time face swap"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; Description: "Launch {#AppName}"; Flags: nowait postinstall; Check: ShouldLaunch

[UninstallDelete]
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\modules"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\workflow"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\ffmpeg.exe"
Type: files; Name: "{app}\ffprobe.exe"
Type: files; Name: "{app}\face_library.json.tmp"

[Code]
const
  LauncherMutex = 'Local\DeepLiveCamLauncher';
  SYNCHRONIZE = $00100000;

var
  UpdateMode: Boolean;
  RuntimeReady: Boolean;
  SetupError: String;

function OpenProcess(dwDesiredAccess: DWORD; bInheritHandle: BOOL; dwProcessId: DWORD): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForSingleObject(hHandle: THandle; dwMilliseconds: DWORD): DWORD;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseHandle(hObject: THandle): BOOL;
  external 'CloseHandle@kernel32.dll stdcall';

function HasSwitch(const Name: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Name) = 0 then
    begin
      Result := True;
      Exit;
    end;
end;

{ /WAITPID=1,2,3: wait (up to 30 s each) for the app that started this update. }
procedure WaitForProcesses(const List: String);
var
  Rest, Item: String;
  P, Pid: Integer;
  Handle: THandle;
begin
  Rest := List + ',';
  while Rest <> '' do
  begin
    P := Pos(',', Rest);
    Item := Trim(Copy(Rest, 1, P - 1));
    Delete(Rest, 1, P);
    Pid := StrToIntDef(Item, 0);
    if Pid > 0 then
    begin
      Handle := OpenProcess(SYNCHRONIZE, False, Pid);
      if Handle <> 0 then
      begin
        Log(Format('Waiting for process %d to exit', [Pid]));
        WaitForSingleObject(Handle, 30000);
        CloseHandle(Handle);
      end;
    end;
  end;
end;

function AppIsRunning: Boolean;
begin
  Result := CheckForMutexes(LauncherMutex);
end;

function InitializeSetup(): Boolean;
var
  Tries: Integer;
begin
  Result := True;
  UpdateMode := HasSwitch('/UPDATE');
  WaitForProcesses(ExpandConstant('{param:WAITPID|}'));
  if UpdateMode then
  begin
    Tries := 0;
    while AppIsRunning and (Tries < 30) do
    begin
      Sleep(500);
      Tries := Tries + 1;
    end;
  end;
  while AppIsRunning do
  begin
    if SuppressibleMsgBox('Deep-Live-Cam is running. Close it, then click Retry.',
         mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

{ Lines from setup_runtime.py: @@STEP / @@DETAIL / @@PCT / @@ERROR, rest is log. }
procedure OnRuntimeOutput(const S: String; const Error, FirstLine: Boolean);
var
  Line: String;
  Value: Integer;
begin
  if Error then
  begin
    Log('Output error: ' + S);
    Exit;
  end;
  Line := Trim(S);
  if Copy(Line, 1, 7) = '@@STEP ' then
    WizardForm.StatusLabel.Caption := Copy(Line, 8, MaxInt) + '...'
  else if Copy(Line, 1, 9) = '@@DETAIL ' then
    WizardForm.FilenameLabel.Caption := Copy(Line, 10, MaxInt)
  else if Line = '@@DETAIL' then
    WizardForm.FilenameLabel.Caption := ''
  else if Copy(Line, 1, 6) = '@@PCT ' then
  begin
    Value := StrToIntDef(Copy(Line, 7, 10), -1);
    if Value >= 0 then
      WizardForm.ProgressGauge.Position := Value;
  end
  else if Copy(Line, 1, 8) = '@@ERROR ' then
  begin
    SetupError := Copy(Line, 9, MaxInt);
    Log('Runtime setup error: ' + SetupError);
  end
  else
    Log(S);
end;

procedure SetUpRuntime;
var
  Python, Params: String;
  Code: Integer;
  Ok: Boolean;
begin
  Python := ExpandConstant('{app}\runtime\python\python.exe');
  Params := '-I -u ' + AddQuotes(ExpandConstant('{app}\installer\setup_runtime.py')) +
            ' --app ' + AddQuotes(ExpandConstant('{app}'));
  WizardForm.ProgressGauge.Min := 0;
  WizardForm.ProgressGauge.Max := 1000;
  repeat
    SetupError := '';
    WizardForm.ProgressGauge.Position := 0;
    WizardForm.StatusLabel.Caption := 'Setting up the AI runtime...';
    WizardForm.FilenameLabel.Caption := '';
    Code := -1;
    try
      Ok := ExecAndLogOutput(Python, Params, ExpandConstant('{app}'), SW_HIDE,
                             ewWaitUntilTerminated, Code, @OnRuntimeOutput) and (Code = 0);
    except
      Ok := False;
      SetupError := GetExceptionMessage;
    end;
    if Ok then
    begin
      RuntimeReady := True;
      Exit;
    end;
    if SetupError = '' then
      SetupError := Format('The setup step stopped with exit code %d.', [Code]);
    Log('Runtime setup failed: ' + SetupError);
  until SuppressibleMsgBox(SetupError + #13#10#13#10 +
          'Click Retry to try again (finished downloads are kept), or Cancel to stop. ' +
          'Details are in ' + ExpandConstant('{app}\logs\install.log') + '.',
          mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY;
  SuppressibleMsgBox('Deep-Live-Cam is installed but not finished setting up. ' +
                     'Run this installer again to complete it.', mbInformation, MB_OK, IDOK);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    SetUpRuntime;
end;

{ After an interactive install: the checkbox. After an update: relaunch. }
function ShouldLaunch: Boolean;
begin
  Result := RuntimeReady and ((not WizardSilent) or UpdateMode);
end;

function InitializeUninstall(): Boolean;
begin
  Result := True;
  while AppIsRunning do
  begin
    if SuppressibleMsgBox('Deep-Live-Cam is running. Close it, then click Retry.',
         mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    if FileExists(ExpandConstant('{app}\face_library.json')) or
       FileExists(ExpandConstant('{app}\switch_states.json')) then
      if SuppressibleMsgBox('Also delete your saved face list and settings?' + #13#10 +
           '(Choose No to keep them for a later reinstall.)',
           mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      begin
        DeleteFile(ExpandConstant('{app}\face_library.json'));
        DeleteFile(ExpandConstant('{app}\switch_states.json'));
      end;
    RemoveDir(ExpandConstant('{app}'));
  end;
end;
