#ifndef MySourceDir
  #define MySourceDir "..\dist\cuda\HPCMTool"
#endif
#ifndef MyOutputBase
  #define MyOutputBase "HPCMTool-Setup-CUDA"
#endif
#ifndef MyAppName
  #define MyAppName "HPCM Tool"
#endif

[Setup]
AppId={{F73D6A8F-3F8A-4B3A-A4EE-2F7E9C7F6A5B}
AppName={#MyAppName}
AppVersion=1.1.0
AppPublisher=Local Build
DefaultDirName={localappdata}\Programs\HPCMTool
DefaultGroupName=HPCM Tool
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
OutputDir=dist
OutputBaseFilename={#MyOutputBase}
Compression=lzma
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\HPCMTool.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "{#MySourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\HPCM Tool"; Filename: "{app}\HPCMTool.exe"
Name: "{autoprograms}\Uninstall HPCM Tool"; Filename: "{uninstallexe}"
Name: "{autodesktop}\HPCM Tool"; Filename: "{app}\HPCMTool.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Classes\.hpcm"; ValueType: string; ValueName: ""; ValueData: "HPCMTool.hpcm"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\HPCMTool.hpcm"; ValueType: string; ValueName: ""; ValueData: "HPCM Compressed Image"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\HPCMTool.hpcm\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\HPCMTool.exe,0"
Root: HKCU; Subkey: "Software\Classes\HPCMTool.hpcm\shell\open"; ValueType: string; ValueName: ""; ValueData: "Decode with HPCM Tool"
Root: HKCU; Subkey: "Software\Classes\HPCMTool.hpcm\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\HPCMTool.exe"" ""%1"""

Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\HPCMTool.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".png"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".jpg"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".jpeg"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".bmp"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".webp"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".tif"; ValueData: ""
Root: HKCU; Subkey: "Software\Classes\Applications\HPCMTool.exe\SupportedTypes"; ValueType: string; ValueName: ".tiff"; ValueData: ""

Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM"; ValueType: string; ValueName: ""; ValueData: "Compress with HPCM Tool"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\HPCMTool.exe,0"
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\CompressWithHPCM\command"; ValueType: string; ValueName: ""; ValueData: """{app}\HPCMTool.exe"" ""%1"""

[Code]
procedure SHChangeNotify(wEventId: LongWord; uFlags: UINT; dwItem1, dwItem2: Integer);
  external 'SHChangeNotify@shell32.dll stdcall';

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    SHChangeNotify($08000000, $0000, 0, 0);
end;
