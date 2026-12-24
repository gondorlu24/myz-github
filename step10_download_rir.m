%% step10_download_rir.m
% DNS-Challenge 4 oda durtu yanitlarini (RIR) indirir ve acar. Her dosya bir
% odanin yankisini tanimlar; step11 bunlarla yankili konusma uretir.
% Acilmis hali yaklasik 6 GB tutar. Yarida kesilirse tekrar calistirilabilir.
%
% Gereken: Windows 10+/macOS/Linux (curl ve tar komutlari hazir gelir).

doDownload = true;                        % false: sadece boyutlari goster
dataRoot   = fullfile(pwd, 'data');       % verinin inecegi klasor

baseURL = "https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband";
blobs = "datasets_fullband.impulse_responses_000.tar.bz2";

if ~isfolder(dataRoot), mkdir(dataRoot); end

for k = 1:numel(blobs)
    url = baseURL + "/" + blobs(k);
    [~, name, ext] = fileparts(blobs(k));
    archive = fullfile(dataRoot, name + ext);
    doneFlag = archive + ".done";
    if isfile(doneFlag)
        fprintf('%s\n  Zaten indirilip acilmis, atlaniyor.\n', name + ext);
        continue;
    end

    % --- Boyut kontrolu (indirmeden) ---
    [~, hdr] = system(sprintf('curl -sI "%s"', url));
    tok = regexp(hdr, '(?i)content-length:\s*(\d+)', 'tokens', 'once');
    if isempty(tok)
        fprintf('%s\n  Boyut okunamadi. Sunucu yaniti:\n%s\n', name + ext, hdr);
    else
        fprintf('%s\n  Arsiv boyutu: %.1f GB\n', name + ext, str2double(tok{1})/1e9);
    end

    if ~doDownload, continue; end

    % --- Indir (yarida kalirsa kaldigi yerden devam eder) ---
    fprintf('  Indiriliyor...\n');
    % x-ms-version basligi: sunucunun "kaldigi yerden devam" (byte range)
    % destegini acar. Baglanti koparsa dongu otomatik devam ettirir.
    status = 1;
    for attempt = 1:100
        status = system(sprintf( ...
            'curl -L -C - -H "x-ms-version: 2019-12-12" -o "%s" "%s"', archive, url));
        if status == 0, break; end
        fprintf('  Baglanti koptu, 10 sn sonra devam ediliyor (deneme %d)...\n', attempt);
        pause(10);
    end
    if status ~= 0
        error('Indirme basarisiz: %s', url);
    end

    % --- Ac ---
    fprintf('  Aciliyor (uzun surebilir)...\n');
    status = system(sprintf('tar -xjf "%s" -C "%s"', archive, dataRoot));
    if status ~= 0
        error('Arsiv acilamadi: %s', archive);
    end
    fclose(fopen(doneFlag, 'w'));          % "bu arsiv bitti" isareti
    delete(archive);                       % arsivi sil, yer acilsin
    fprintf('  Tamam.\n');
end

if doDownload
    rir = dir(fullfile(dataRoot, '**', 'impulse_responses', '**', '*.wav'));
    fprintf('\nBulunan RIR dosyasi: %d (%.1f GB)\n', numel(rir), sum([rir.bytes])/1e9);
end
