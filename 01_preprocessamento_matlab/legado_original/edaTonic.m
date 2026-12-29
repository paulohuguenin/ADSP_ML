 function [chosenAlpha,chosenBeta,blockSize]=edaTonic(kSignal)



    disp(['Lendo arquivo ' num2str(kSignal)]);
    ['Subject' num2str(kSignal) '_AccTempEDA.hea']
   [origSignal,Fs,tm]= rdsamp(['Subject' num2str(kSignal) '_AccTempEDA.hea']);
    signal = origSignal(:,5);
%     signal = decimate(signal,8);
    % normSig = norm(signal);
    % signal = signal/normSig;
    %blockSize=256;
  
    if (kSignal==7 || kSignal==17)
        blockSize = 128;
    elseif(kSignal==1)
        blockSize=512;
    else %(kSignal==2 || kSignal==9 || kSignal==10 || kSignal==12 || kSignal==13)
        blockSize = 256; 
    end
   
    nBlock = ceil(length(signal)/blockSize);
    % signal = [signal; zeros(nBlock*blockSize-length(signal),1)];
    % nBlock = 1;
    r = zeros(blockSize,1);
    chosenR = zeros(blockSize,1);
    chosenAlpha = zeros(nBlock,1);
    chosenBeta = zeros(nBlock,1);
    ap = zeros(length(signal),1);
    normBlock = zeros(nBlock,1);
    % discBeta = 10^(-3)*(-1:0.001:1);
    fl = 0;
    % alpha=-10:0.001:10;
    % beta=-10:0.001:10;
    disp('Calculando mínimos quadrados');
    
    for kBlock = 1:nBlock
        disp(['Bloco: ' num2str(kBlock)]);
        ini = blockSize*(kBlock-1)+1
        fim = blockSize*kBlock

        if kBlock == ceil(length(signal)/blockSize)

            v = signal(ini:end);
        else
            v = signal(ini:fim);
        end
        
%         d = decimate(v,8);
        
        kAlpha = max(v);
        
%         kAlpha = max(d);
        
        discAlpha = -kAlpha:0.001:kAlpha;
%         
        kBeta1 = abs((max(v)-min(v))/(find(v == max(v),1,'first')-find(v == min(v),1,'first')));
        kBeta2 = abs((max(v)-min(v))/(find(v == max(v),1,'first')-find(v == min(v),1,'last')));
        kBeta3 = abs((max(v)-min(v))/(find(v == max(v),1,'last')-find(v == min(v),1,'first')));
        kBeta4 = abs((max(v)-min(v))/(find(v == max(v),1,'last')-find(v == min(v),1,'last')));
        
        kBeta = mean([kBeta1,kBeta2,kBeta3,kBeta4]);
%         kBeta = abs((max(d)-min(d))/(find(d == max(d),1,'first')-find(d == min(d),1,'first')));

        j = 0;
        num = 0;

        while floor(num) == 0
            num = kBeta * 10^j;
            j = j+1;
        end
        
        discBeta = -2*kBeta:10^(-j):2*kBeta;
    %     normBlock(kBlock) = norm(v);
    %     v = v./normBlock(kBlock);

        if (kBlock == 1)
            k = 1;
            vr2 = zeros(length(discAlpha)*length(discBeta),1);
            alphaList = zeros(length(discAlpha)*length(discBeta),1);
            betaList = zeros(length(discAlpha)*length(discBeta),1);
            for beta = discBeta
                for alpha = discAlpha
                    for i = 1:blockSize
                        r(i) = alpha + beta*i;
                        vr2(k) = vr2(k) + (v(i)-r(i))^2;
                        alphaList(k) = alpha;
                        betaList(k) = beta;
                    end
                    k = k+1;
                end            
            end

        elseif (kBlock == ceil(length(signal)/blockSize))
            k = 1;
            r = zeros(length(v),1);
            vr2 = zeros(length(discBeta),1);
            alphaList = zeros(length(discBeta),1);
            betaList = zeros(length(discBeta),1);
            alpha = chosenR(end,(kBlock-1));
            for beta = discBeta
                for i = 1:length(v)
                    r(i) = alpha + beta*i;
                    vr2(k) = vr2(k) + (v(i)-r(i))^2;
                    alphaList(k) = alpha;
                    betaList(k) = beta;
                end
                k = k+1;
            end 

        else
            disp('AQUI')
            k = 1;
            vr2 = zeros(length(discBeta),1);
            length(vr2);
            alphaList = zeros(length(discBeta),1);
            betaList = zeros(length(discBeta),1);
            alpha = chosenR(end,(kBlock-1));
            for beta = discBeta
                for i = 1:blockSize
                    r(i) = alpha + beta*i;
                    vr2(k) = vr2(k) + (v(i)-r(i))^2;
                    alphaList(k) = alpha;
                    betaList(k) = beta;
                end
                k = k+1;
            end
        end
        
        chosenAlpha(kBlock) = alphaList(vr2==min(vr2));
        chosenBeta(kBlock) = betaList(vr2==min(vr2));

        for i = 1:blockSize
            chosenR(i,kBlock) = chosenAlpha(kBlock) + chosenBeta(kBlock)*i;
        end

        if kBlock == ceil(length(signal)/blockSize)

            ap(ini:end) = v-chosenR(1:length(v),kBlock);
        else
            ap(ini:fim) = v-chosenR(:,kBlock);
        end
    end
  %{  
    disp('Gerando gráficos');
%     ap = ap + abs(min(ap));
    figure;
    subplot(2,1,1);
    hold on;
    plot(signal,'r');
    plot(signal-ap,'g--');
%     t = ap(ap<-0.05);
%     ap = ap + abs(mean(t));
    plot(ap,'b');
    hold off;
%     figure;
    subplot(2,1,2);
    plot(decimate(ap,8),'b');
    hold on;
    plot(decimate(signal,8),'r');
%     plot(signal-ap,'--');
    hold off;
    drawnow;
    
%     ap = ap - min(ap);
    
    decap = decimate(ap,8)./max(abs(min(decimate(ap,8))),abs(max(decimate(ap,8))));
    
    audiowrite(['eda' num2str(kSignal) '.wav'],decap,8);
   %} 
end