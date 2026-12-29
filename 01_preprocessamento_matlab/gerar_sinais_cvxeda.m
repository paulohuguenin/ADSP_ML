%% Pré-processamento de Sinais de EDA (Capítulo 1 da Dissertação)
% Lê os 20 sinais da base PhysioNet (Non-EEG Dataset for Assessment of
% Neurological Status), aplica filtro passa-baixa FIR (corte em 0,5 Hz)
% e separa as componentes tônica e fásica via cvxEDA (Greco et al., 2015).
%
% Pré-requisitos no MATLAB:
%   1. Signal Processing Toolbox (fir1, filtfilt)
%   2. Optimization Toolbox (quadprog)
%   3. Pasta com os arquivos Subject1_AccTempEDA.hea/.dat .. Subject20_AccTempEDA.hea/.dat
%
% Uso:
%   Ajuste `rawDataDir` abaixo para a pasta onde os arquivos da PhysioNet foram extraídos
%   e execute este script no MATLAB.

clear; clc;

scriptDir  = fileparts(mfilename('fullpath'));
rawDataDir = fullfile(scriptDir, '..', 'dados', 'physionet_bruto');
outDir     = fullfile(scriptDir, '..', 'dados', 'sinais_eda_cvx');

if ~exist(outDir, 'dir')
    mkdir(outDir);
end

if ~exist(rawDataDir, 'dir')
    error(['Pasta de dados brutos não encontrada: %s\n' ...
           'Baixe a base PhysioNet Non-EEG (ver dados/README.md) e extraia nessa pasta.'], rawDataDir);
end

addpath(scriptDir);
addpath(rawDataDir);

% Parâmetros do filtro passa-baixa (Fs = 8 Hz -> Fc = 0,5 Hz -> Wn = 0,5 / (8/2) = 0,125)
ordemFiltro = 100;
wnCorte     = 0.125;
h           = fir1(ordemFiltro, wnCorte, 'low');

% Sinais a processar (1 a 20)
sinais = 1:20;

for kSignal = sinais
    heaFile = fullfile(rawDataDir, sprintf('Subject%d_AccTempEDA.hea', kSignal));
    if ~exist(heaFile, 'file')
        warning('Arquivo não encontrado (pulando): %s', heaFile);
        continue;
    end

    fprintf('[%2d/20] Lendo Subject%d_AccTempEDA.hea...\n', kSignal, kSignal);
    [origSignal, Fs, ~] = rdsamp(heaFile);
    signalOrig = origSignal(:, 5); % Coluna 5 = canal EDA

    % Filtragem passa-baixa sem distorção de fase
    signalFilt = filtfilt(h, 1, signalOrig);

    % Separação tônica / fásica via otimização convexa (cvxEDA)
    % Parâmetros padrão da dissertação (Seção 1.7.3):
    %   tau0 = 2.0, tau1 = 0.7, delta_knot = 10 s, alpha = 8e-4, gamma = 1e-2
    [phasic, ~, ~, ~, ~, ~, ~] = cvxEDA(signalFilt, 1/Fs);

    % Normalização segura para escrita em WAV (evita clipping se amplitude > 1)
    maxAbs = max(abs(phasic));
    if maxAbs > 1.0
        phasicOut = phasic / maxAbs;
    else
        phasicOut = phasic;
    end

    wavPath = fullfile(outDir, sprintf('edaCvxBate%d.wav', kSignal));
    audiowrite(wavPath, phasicOut, Fs);
    fprintf('        Salvo: %s (N=%d amostras, Fs=%g Hz)\n', wavPath, length(phasicOut), Fs);
end

fprintf('Pré-processamento concluído!\n');
