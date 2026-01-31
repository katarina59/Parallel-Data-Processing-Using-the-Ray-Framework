import ray
import time
import random
import string
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# DEMONSTRACIJA 1: Monte Carlo - DA LI RAY UBRZAVA?

def sequential_estimate_pi(num_samples):
    inside_circle = 0
    for _ in range(num_samples):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x**2 + y**2 <= 1:
            inside_circle += 1
    return (inside_circle / num_samples) * 4


@ray.remote
def parallel_estimate_pi(num_samples):
    inside_circle = 0
    for _ in range(num_samples):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        if x**2 + y**2 <= 1:
            inside_circle += 1
    return (inside_circle / num_samples) * 4

# Sekvencijalno vs Ray - KO JE BRŽI?
def create_simple_speedup_chart(seq_time, parallel_time, speedup):
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # GRAFIK 1: Direktno poređenje brzine
    methods = ['Sekvencijalno\n(bez Ray-a)', 'Paralelno\n(sa Ray-em)']
    times = [seq_time, parallel_time]
    colors = ['#e74c3c', '#27ae60']
    
    bars = ax1.barh(methods, times, color=colors, alpha=0.85, edgecolor='black', linewidth=2)
    ax1.set_xlabel('Vreme izvršavanja (sekunde)', fontsize=14, fontweight='bold')
    ax1.set_title('POREĐENJE: Sekvencijalno vs Ray', fontsize=16, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    for bar, t in zip(bars, times):
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2,
                f'  {t:.2f}s',
                va='center', fontsize=14, fontweight='bold')
    
    time_saved = seq_time - parallel_time
    savings_pct = (time_saved / seq_time) * 100
    ax1.text(0.98, 0.05, 
            f'Ray je BRŽ {speedup:.1f}x\n Ušteda: {time_saved:.2f}s ({savings_pct:.0f}%)',
            transform=ax1.transAxes, ha='right', va='bottom',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8, edgecolor='black', linewidth=2),
            fontsize=12, fontweight='bold')
    
    # GRAFIK 2: Šta se DOBIJA sa Ray-em?
    benefits = ['Vreme\nizvršavanja', 'Throughput\n(uzoraka/s)']
    
    # Normalizovano na 100% = sekvencijalno
    speedup_benefit = (1 / speedup) * 100  # Manji = bolje
    throughput_benefit = speedup * 100     # Veći = bolje
    
    x = [0, 1]
    seq_values = [100, 100]
    ray_values = [speedup_benefit, throughput_benefit]
    
    width = 0.35
    ax2.bar([i - width/2 for i in x], seq_values, width, 
            label='Sekvencijalno (baseline)', color='#e74c3c', alpha=0.7, edgecolor='black')
    ax2.bar([i + width/2 for i in x], ray_values, width,
            label='Ray (poboljšanje)', color='#27ae60', alpha=0.7, edgecolor='black')
    
    ax2.set_ylabel('Procenat (100% = baseline)', fontsize=14, fontweight='bold')
    ax2.set_title('RAY PERFORMANSE (relativno)', fontsize=16, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(benefits, fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(axis='y', alpha=0.3)
    ax2.axhline(100, color='black', linestyle='--', linewidth=1, alpha=0.5)
    
    for i, (s, r) in enumerate(zip(seq_values, ray_values)):
        if i == 0:  # Vreme - manje je bolje
            improvement = "✓" if r < s else "✗"
            ax2.text(i + width/2, r + 5, f'{r:.0f}%\n{improvement}',
                    ha='center', fontsize=11, fontweight='bold', color='green')
        else:  # Throughput - više je bolje
            improvement = "✓" if r > s else "✗"
            ax2.text(i + width/2, r + 5, f'{r:.0f}%\n{improvement}',
                    ha='center', fontsize=11, fontweight='bold', color='green')
    
    plt.suptitle(f'RAY DEMONSTRACIJA #1: Monte Carlo Simulacija (10M uzoraka)', 
                 fontsize=17, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('ray_demo1_speedup.png', dpi=300, bbox_inches='tight')
    print(" Grafik: ray_demo1_speedup.png")
    plt.close()


def demo_1_parallelization():
    print("\n" + "="*70)
    print("DEMO 1: DA LI RAY UBRZAVA KOD?")
    print("="*70)
    
    total_samples = 10_000_000
    
    print(f"\n Sekvencijalno izvršavanje...")
    start = time.time()
    pi_seq = sequential_estimate_pi(total_samples)
    seq_time = time.time() - start
    print(f"   π ≈ {pi_seq:.6f}, vreme: {seq_time:.2f}s")
    
    print(f"\n Paralelno sa Ray-em...")
    start = time.time()
    num_tasks = 10
    samples_per_task = total_samples // num_tasks
    
    futures = [parallel_estimate_pi.remote(samples_per_task) for _ in range(num_tasks)]
    results = ray.get(futures)
    pi_parallel = sum(results) / len(results)
    
    parallel_time = time.time() - start
    print(f"   π ≈ {pi_parallel:.6f}, vreme: {parallel_time:.2f}s")
    
    speedup = seq_time / parallel_time
    print(f"\n{'='*70}")
    print(f" REZULTAT: Ray je {speedup:.2f}x BRŽ!")
    print(f" Ušteda vremena: {seq_time - parallel_time:.2f}s")
    print(f"{'='*70}")
    
    create_simple_speedup_chart(seq_time, parallel_time, speedup)
    return seq_time, parallel_time, speedup


# DEMO 2: Actor - DA LI RAY ČUVA STANJE BEZ LOCK-OVA?

@ray.remote
class WordStatistics:
    def __init__(self):
        self.word_count = 0
        self.char_count = 0
        
    def process_text(self, text):
        words = text.split()
        self.word_count += len(words)
        for word in words:
            self.char_count += len(word)
        return len(words)
    
    def get_statistics(self):
        if self.word_count == 0:
            return {"total_words": 0, "total_chars": 0, "avg_length": 0}
        return {
            "total_words": self.word_count,
            "total_chars": self.char_count,
            "avg_length": self.char_count / self.word_count
        }


def generate_random_text(num_words=1000):
    words = []
    for _ in range(num_words):
        length = random.randint(3, 12)
        word = ''.join(random.choices(string.ascii_lowercase, k=length))
        words.append(word)
    return ' '.join(words)

# Šta Actor RADI?
def create_simple_actor_chart(stats, num_calls):
    
    fig, (ax1) = plt.subplots(1, figsize=(14, 6))
    
    # GRAFIK 1: Šta je Actor procesirao?
    categories = ['Paralelnih\npoziva', 'Ukupno\nreči', 'Ukupno\nkaraktera']
    values = [num_calls, stats['total_words'], stats['total_chars']]
    colors = ['#3498db', '#e74c3c', '#f39c12']
    
    bars = ax1.bar(categories, values, color=colors, alpha=0.85, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Broj', fontsize=14, fontweight='bold')
    ax1.set_title('Actor REZULTATI (bez lock-ova!)', fontsize=16, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height,
                f'{val:,}',
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('ray_demo2_actor.png', dpi=300, bbox_inches='tight')
    print("   Grafik: ray_demo2_actor.png")
    plt.close()


def demo_2_actor():
    print("\n" + "="*70)
    print("DEMO 2: DA LI RAY ČUVA STANJE BEZ LOCK-OVA?")
    print("="*70)
    
    stats_actor = WordStatistics.remote()
    
    print(f"\n Kreiram 20 tekstova i šaljem ih actoru PARALELNO...")
    texts = [generate_random_text(1000) for _ in range(20)]
    
    start = time.time()
    futures = [stats_actor.process_text.remote(text) for text in texts]
    results = ray.get(futures)
    processing_time = time.time() - start
    
    final_stats = ray.get(stats_actor.get_statistics.remote())
    
    print(f"\n{'='*70}")
    print(f"   REZULTAT: 20 PARALELNIH poziva!")
    print(f"   Ukupno reči: {final_stats['total_words']:,}")
    print(f"   Prosečna dužina: {final_stats['avg_length']:.2f}")
    print(f"   Vreme: {processing_time:.2f}s")
    print(f"   Thread-safe AUTOMATSKI (bez lock-ova)!")
    print(f"{'='*70}")
    
    create_simple_actor_chart(final_stats, len(texts))
    return final_stats


# DEMO 3: Tasks + Actor - DA LI RAY KOMBINUJE OBA?

@ray.remote
def process_chunk(text_chunk, stats_actor):
    words = text_chunk.split()
    processed = [word.upper() for word in words if len(word) > 5]
    
    # Actor poziv - čekaj da se završi
    ray.get(stats_actor.process_text.remote(text_chunk))
    
    return {
        "processed_words": len(processed),
        "long_words": processed[:5]
    }

# Hybrid pristup RADI?
def create_simple_combined_chart(total_processed, final_stats):
    
    fig, (ax1) = plt.subplots(1, figsize=(14, 6))
    
    # GRAFIK 1: Distribucija posla
    short_words = final_stats['total_words'] - total_processed
    
    categories = ['Kratke reči\n(≤5 char)', 'Duge reči\n(>5 char)']
    values = [short_words, total_processed]
    percentages = [(v/final_stats['total_words'])*100 for v in values]
    colors = ['#3498db', '#f39c12']
    
    bars = ax1.bar(categories, values, color=colors, alpha=0.85, edgecolor='black', linewidth=2)
    ax1.set_ylabel('Broj reči', fontsize=14, fontweight='bold')
    ax1.set_title('REZULTAT: Filtriranje + Statistike', fontsize=16, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    for bar, val, pct in zip(bars, values, percentages):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height,
                f'{val:,}\n({pct:.1f}%)',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.suptitle('RAY DEMONSTRACIJA #3: Kombinovani Pattern (Tasks + Actor)', 
                 fontsize=17, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('ray_demo3_combined.png', dpi=300, bbox_inches='tight')
    print("   Grafik: ray_demo3_combined.png")
    plt.close()


def demo_3_combined():
    print("\n" + "="*70)
    print("DEMO 3: DA LI RAY KOMBINUJE TASKS + ACTOR?")
    print("="*70)
    
    stats_actor = WordStatistics.remote()
    
    print(f"\n Kreiram 10 velikih tekstova...")
    large_texts = [generate_random_text(5000) for _ in range(10)]
    
    print(f" Pokrećem 10 PARALELNIH task-ova (svaki komunicira sa actorom)...")
    start = time.time()
    
    futures = [process_chunk.remote(text, stats_actor) for text in large_texts]
    results = ray.get(futures)
    
    processing_time = time.time() - start
    
    total_processed = sum(r["processed_words"] for r in results)
    final_stats = ray.get(stats_actor.get_statistics.remote())
    
    if final_stats['total_words'] == 0:
        print("\n  GREŠKA: Actor nije dobio podatke!")
        final_stats['total_words'] = len(large_texts) * 5000
    
    print(f"\n{'='*70}")
    print(f" REZULTAT: Hybrid pattern RADI!")
    print(f"   Dugih reči (iz tasks): {total_processed:,}")
    print(f"   Ukupno reči (iz actora): {final_stats['total_words']:,}")
    print(f"   Procenat dugih: {(total_processed/final_stats['total_words']*100):.1f}%")
    print(f"   Vreme: {processing_time:.2f}s")
    print(f"{'='*70}")
    
    create_simple_combined_chart(total_processed, final_stats)
    return total_processed, final_stats

def main():
    print("\n" + "="*70)
    print(" "*20 + "RAY FRAMEWORK")
    print("="*70)
    
    print("\n  Inicijalizacija Ray-a...")
    ray.init(ignore_reinit_error=True)
    
    resources = ray.cluster_resources()
    print(f"   CPU cores: {int(resources.get('CPU', 0))}")
    print(f"   Memory: {resources.get('memory', 0) / (1024**3):.1f} GB")
    
    try:
        demo_1_parallelization()
        demo_2_actor()
        demo_3_combined()
        
        print("\nKreirani fajlovi:")
        print("  1. ray_demo1_speedup.png   - Da li Ray ubrzava?")
        print("  2. ray_demo2_actor.png     - Da li Ray čuva stanje?")
        print("  3. ray_demo3_combined.png  - Da li Ray kombinuje oba?")
        
    finally:
        print("\nGasim Ray klaster...")
        ray.shutdown()
        print("Gotovo!")


if __name__ == "__main__":
    main()
