model = 'harmonic_rectifier';

harmonics = {
    '[5  0.06   0  2]'
    '[7  0.05   0  1]'
    '[11 0.035  0  2]'
    '[13 0.03   0  1]'
    '[17 0.02   0  2]'
    '[19 0.0176 0  1]'
};
orders = [5 7 11 13 17 19];

set_param([model '/RL'], 'Resistance', '36.75');

figure;
results = struct();

for k = 1:length(harmonics)
    set_param([model '/Three-Phase Programmable Voltage Source'], ...
               'HarmonicA', harmonics{k});

    simOut = sim(model, 'StopTime', '0.15');

    % Trim to steady-state window: 0.05s to 0.15s
    t_full = simOut.i_r.Time;
    mask = t_full >= 0.05;

    results(k).order = orders(k);
    results(k).t   = t_full(mask) - 0.05;   % re-zero time to start at 0
    results(k).v_r = simOut.v_r.Data(mask);
    results(k).v_y = simOut.v_y.Data(mask);
    results(k).v_b = simOut.v_b.Data(mask);
    results(k).i_r = simOut.i_r.Data(mask);
    results(k).i_y = simOut.i_y.Data(mask);
    results(k).i_b = simOut.i_b.Data(mask);

    subplot(2,3,k);
    plot(results(k).t, results(k).i_r);
    title(sprintf('%dth harmonic (steady-state)', orders(k)));
    xlabel('t (s)'); ylabel('i_r (A)');
end

save('harmonic_sweep_results_v2.mat', 'results');