function Y = nsToFreqImage(X)
% nsToFreqImage  Ag icinde kullanilan bicim donusturucu.
%
% Girdi katmani her zaman dilimini "257 ayri ozellik" olarak verir.
% Evrisim katmaninin frekans ekseni boyunca kayabilmesi icin bunu
% "257 nokta uzunlugunda, tek kanalli bir serit" olarak yeniden etiketler.
% Sayilar degismez; sadece boyutlarin anlami degisir.
%
%   Girdi : C x B x T  (ozellik, grup, zaman)   ya da  C x T
%   Cikti : S x C x B x T  (frekans, kanal = 1, grup, zaman)  ya da  S x C x T

    nC   = size(X, finddim(X, "C"));
    bDim = finddim(X, "B");
    tDim = finddim(X, "T");
    nT = 1;
    if ~isempty(tDim), nT = size(X, tDim); end

    if isempty(bDim)
        Y = dlarray(reshape(stripdims(X), nC, 1, nT), "SCT");
    else
        nB = size(X, bDim);
        Y = dlarray(reshape(stripdims(X), nC, 1, nB, nT), "SCBT");
    end
end
