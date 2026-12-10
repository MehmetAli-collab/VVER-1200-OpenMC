Option Explicit

Dim shell, shellApp, fso, workbenchDir, host, port, url, cmd, i, ready

Set shell = CreateObject("WScript.Shell")
Set shellApp = CreateObject("Shell.Application")
Set fso = CreateObject("Scripting.FileSystemObject")

workbenchDir = fso.GetParentFolderName(WScript.ScriptFullName)
host = "127.0.0.1"
port = "8080"
url = "http://" & host & ":" & port

Function IsServerReady(checkUrl, timeoutSec)
    IsServerReady = False
    On Error Resume Next
    Dim req, finished, statusCode
    Set req = CreateObject("WinHttp.WinHttpRequest.5.1")
    req.SetProxy 1
    req.SetTimeouts 1000, 1000, 1000, 1000
    req.Open "GET", checkUrl, True
    req.Send
    If Err.Number = 0 Then
        finished = req.WaitForResponse(timeoutSec)
        If Err.Number = 0 Then
            If finished Then
                statusCode = req.Status
                If Err.Number = 0 Then
                    If statusCode = 200 Then
                        IsServerReady = True
                    End If
                End If
            Else
                req.Abort
            End If
        Else
            req.Abort
        End If
    End If
    Err.Clear
    On Error GoTo 0
End Function

' Quick 1-second check: if server is already listening, open browser immediately
If IsServerReady(url & "/api/history", 1) Then
    shellApp.ShellExecute url, "", "", "open", 1
    WScript.Quit 0
End If

' Start OpenMC Workbench server inside WSL completely hidden (0 = vbHide, no CMD window)
cmd = "wsl.exe --cd """ & workbenchDir & """ -- bash -lc ""mkdir -p runs && exec flock -n runs/workbench.lock ${MICROMAMBA_EXE:-$HOME/bin/micromamba} run -n openmc-env python -u server.py --host " & host & " --port " & port & " > runs/workbench_server.log 2>&1"""
shell.Run cmd, 0, False

' Give WSL + Python a brief head start, then poll up to ~25 seconds
WScript.Sleep 1500
ready = False
For i = 1 To 20
    If IsServerReady(url & "/api/history", 1) Then
        ready = True
        Exit For
    End If
    WScript.Sleep 300
Next

If ready Then
    shellApp.ShellExecute url, "", "", "open", 1
Else
    shell.Popup "VVER-1200 OpenMC Workbench sunucusu yanit vermedi." & vbCrLf & _
                "Log dosyasi: " & workbenchDir & "\runs\workbench_server.log", _
                10, "VVER-1200 OpenMC Workbench", 48
End If
