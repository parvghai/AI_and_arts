[Setup]
AppId={{BD773150-B88F-44D5-A673-FC0929C62E49}
AppName=Vinyl Studio
AppVersion=1.0.0
AppPublisher=Vinyl Studio
AppPublisherURL=https://github.com/parvghai/AI_and_arts
DefaultDirName={localappdata}\Programs\Vinyl Studio
DefaultGroupName=Vinyl Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
OutputDir=..\..\release
OutputBaseFilename=VinylStudio-Setup-v1.0.0-x64
SetupIconFile=vinyl.ico
UninstallDisplayIcon={app}\VinylStudio.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\..\dist\VinylStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Vinyl Studio"; Filename: "{app}\VinylStudio.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Vinyl Studio"; Filename: "{app}\VinylStudio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\VinylStudio.exe"; Description: "Launch Vinyl Studio"; Flags: nowait postinstall skipifsilent
