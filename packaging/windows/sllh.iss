; SLLH kurulum sihirbazı (Inno Setup 6). CI çağırır:
;   iscc /DAppVersion=0.2.0 /DArch=x64 /DSourceDir=..\..\dist\stage\SLLH /DOutputDir=..\..\dist\packages /DOutputName=sllh-0.2.0-windows-x64-setup sllh.iss
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Arch
  #define Arch "x64"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\stage\SLLH"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\packages"
#endif
#ifndef OutputName
  #define OutputName "sllh-setup"
#endif

[Setup]
AppId={{8E0F6A52-6B3B-4C4E-9B4C-5A1D3E7F2C10}
AppName=SLLH
AppVerName=SLLH {#AppVersion}
AppVersion={#AppVersion}
AppPublisher=Gubir34
AppPublisherURL=https://github.com/Gubir34/self-learning-llm-harness
AppSupportURL=https://github.com/Gubir34/self-learning-llm-harness/issues
DefaultDirName={autopf}\SLLH
DefaultGroupName=SLLH
DisableProgramGroupPage=yes
; Yönetici izni gerekmez; kullanıcı isterse "tüm kullanıcılar için" seçebilir
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\..\LICENSE
SetupIconFile=..\icons\sllh.ico
UninstallDisplayIcon={app}\sllh-gui.exe
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
#if Arch == "arm64"
ArchitecturesAllowed=arm64
ArchitecturesInstallIn64BitMode=arm64
#else
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#endif

[Languages]
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addtopath"; Description: "Terminalden 'sllh' komutuyla açılabilsin (PATH'e ekle)"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\SLLH"; Filename: "{app}\sllh-gui.exe"
Name: "{autoprograms}\SLLH (terminal)"; Filename: "{app}\sllh-tui.exe"
Name: "{autodesktop}\SLLH"; Filename: "{app}\sllh-gui.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; \
  Tasks: addtopath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Run]
Filename: "{app}\sllh-gui.exe"; Description: "SLLH'yi başlat"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsAddPath(Dir: string): Boolean;
var Path: string;
begin
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', Path) then
    Result := True
  else
    Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Path) + ';') = 0;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var Path, Dir: string; P: Integer;
begin
  if CurUninstallStep <> usPostUninstall then Exit;
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', Path) then Exit;
  Dir := ExpandConstant('{app}');
  P := Pos(';' + Uppercase(Dir), Uppercase(Path));
  if P > 0 then begin
    Delete(Path, P, Length(Dir) + 1);
    RegWriteExpandStringValue(HKCU, 'Environment', 'Path', Path);
  end;
end;
