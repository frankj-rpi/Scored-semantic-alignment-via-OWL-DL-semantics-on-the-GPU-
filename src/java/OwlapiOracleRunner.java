import java.io.BufferedReader;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.semanticweb.elk.owlapi.ElkReasonerFactory;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.OWLClassAssertionAxiom;
import org.semanticweb.owlapi.model.IRI;
import org.semanticweb.owlapi.model.OWLClass;
import org.semanticweb.owlapi.model.OWLDataFactory;
import org.semanticweb.owlapi.model.OWLNamedIndividual;
import org.semanticweb.owlapi.model.OWLAxiom;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyManager;
import org.semanticweb.owlapi.reasoner.InferenceType;
import org.semanticweb.owlapi.reasoner.OWLReasoner;
import org.semanticweb.owlapi.reasoner.OWLReasonerFactory;

import openllet.owlapi.OpenlletReasonerFactory;

public final class OwlapiOracleRunner {
    private static final class AssertionCheck {
        final String id;
        final String individualIri;
        final String classIri;

        AssertionCheck(String id, String individualIri, String classIri) {
            this.id = id;
            this.individualIri = individualIri;
            this.classIri = classIri;
        }
    }

    private OwlapiOracleRunner() {
    }

    private static OWLReasonerFactory createFactory(String reasonerName) {
        String normalized = reasonerName.trim().toLowerCase();
        switch (normalized) {
            case "elk":
                return new ElkReasonerFactory();
            case "hermit":
                return new org.semanticweb.HermiT.ReasonerFactory();
            case "openllet":
            case "pellet":
                return new OpenlletReasonerFactory();
            default:
                throw new IllegalArgumentException("Unsupported OWLAPI reasoner: " + reasonerName);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 2 && "--probe".equals(args[0])) {
            OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
            manager.getOWLDataFactory();
            createFactory(args[1]);
            System.out.println("PROBE_OK");
            return;
        }

        if (args.length == 4 && "--check-assertions".equals(args[0])) {
            runConsistencyChecks(args[1], Path.of(args[2]), Path.of(args[3]), false);
            return;
        }

        if (args.length == 4 && "--check-assertion-batch".equals(args[0])) {
            runConsistencyChecks(args[1], Path.of(args[2]), Path.of(args[3]), true);
            return;
        }

        if (args.length != 4) {
            System.err.println(
                "Usage: OwlapiOracleRunner <reasoner> <ontology.owl> <targets.tsv> <candidates.txt>\n"
                + "   or: OwlapiOracleRunner --check-assertions <reasoner> <ontology.owl> <checks.tsv>\n"
                + "   or: OwlapiOracleRunner --check-assertion-batch <reasoner> <ontology.owl> <checks.tsv>"
            );
            System.exit(2);
        }

        String reasonerName = args[0];
        Path ontologyPath = Path.of(args[1]);
        Path targetsPath = Path.of(args[2]);
        Path candidatesPath = Path.of(args[3]);

        Map<String, String> targetToQueryClass = new LinkedHashMap<>();
        try (BufferedReader reader = Files.newBufferedReader(targetsPath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isEmpty()) {
                    continue;
                }
                String[] parts = line.split("\t", 2);
                if (parts.length != 2) {
                    throw new IllegalArgumentException("Invalid target mapping line: " + line);
                }
                targetToQueryClass.put(parts[0], parts[1]);
            }
        }

        Set<String> candidates = new LinkedHashSet<>();
        try (BufferedReader reader = Files.newBufferedReader(candidatesPath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.isEmpty()) {
                    candidates.add(line);
                }
            }
        }

        long setupStartNanos = System.nanoTime();
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = manager.loadOntologyFromOntologyDocument(new File(ontologyPath.toString()));
        OWLReasonerFactory factory = createFactory(reasonerName);
        OWLReasoner reasoner = factory.createReasoner(ontology);
        long setupElapsedMillis = Math.round((System.nanoTime() - setupStartNanos) / 1_000_000.0);

        long startNanos = System.nanoTime();
        reasoner.precomputeInferences(InferenceType.CLASS_HIERARCHY, InferenceType.CLASS_ASSERTIONS);
        long precomputeElapsedMillis = Math.round((System.nanoTime() - startNanos) / 1_000_000.0);

        long queryStartNanos = System.nanoTime();
        for (Map.Entry<String, String> entry : targetToQueryClass.entrySet()) {
            String targetIri = entry.getKey();
            String queryClassIri = entry.getValue();
            OWLClass queryClass = manager.getOWLDataFactory().getOWLClass(IRI.create(queryClassIri));
            for (OWLNamedIndividual individual : reasoner.getInstances(queryClass, false).getFlattened()) {
                String iri = individual.getIRI().toString();
                if (candidates.contains(iri)) {
                    System.out.println("MEMBER\t" + targetIri + "\t" + iri);
                }
            }
        }
        long queryElapsedMillis = Math.round((System.nanoTime() - queryStartNanos) / 1_000_000.0);

        System.out.println("ELAPSED_MS\t" + (setupElapsedMillis + precomputeElapsedMillis + queryElapsedMillis));
        System.out.println("SETUP_MS\t" + setupElapsedMillis);
        System.out.println("PREPROCESS_MS\t" + precomputeElapsedMillis);
        System.out.println("POSTPROCESS_MS\t" + queryElapsedMillis);

        reasoner.dispose();
    }

    private static List<AssertionCheck> loadAssertionChecks(Path checksPath) throws Exception {
        List<AssertionCheck> checks = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(checksPath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isEmpty()) {
                    continue;
                }
                String[] parts = line.split("\t", 3);
                if (parts.length != 3) {
                    throw new IllegalArgumentException("Invalid assertion check line: " + line);
                }
                checks.add(new AssertionCheck(parts[0], parts[1], parts[2]));
            }
        }
        return checks;
    }

    private static OWLClassAssertionAxiom buildClassAssertion(
        OWLDataFactory dataFactory,
        AssertionCheck check
    ) {
        OWLNamedIndividual individual = dataFactory.getOWLNamedIndividual(IRI.create(check.individualIri));
        OWLClass targetClass = dataFactory.getOWLClass(IRI.create(check.classIri));
        return dataFactory.getOWLClassAssertionAxiom(targetClass, individual);
    }

    private static boolean isConsistentWithAssertions(
        String reasonerName,
        Set<OWLAxiom> baseAxioms,
        List<OWLClassAssertionAxiom> assertions
    ) throws Exception {
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = manager.createOntology(baseAxioms);
        for (OWLClassAssertionAxiom assertion : assertions) {
            manager.addAxiom(ontology, assertion);
        }
        OWLReasonerFactory factory = createFactory(reasonerName);
        OWLReasoner reasoner = factory.createReasoner(ontology);
        try {
            return reasoner.isConsistent();
        } finally {
            reasoner.dispose();
        }
    }

    private static void runConsistencyChecks(
        String reasonerName,
        Path ontologyPath,
        Path checksPath,
        boolean batchMode
    ) throws Exception {
        long setupStartNanos = System.nanoTime();
        OWLOntologyManager baseManager = OWLManager.createOWLOntologyManager();
        OWLOntology baseOntology = baseManager.loadOntologyFromOntologyDocument(new File(ontologyPath.toString()));
        Set<OWLAxiom> baseAxioms = new LinkedHashSet<>(baseOntology.getAxioms());
        OWLDataFactory dataFactory = baseManager.getOWLDataFactory();
        List<AssertionCheck> checks = loadAssertionChecks(checksPath);
        long setupElapsedMillis = Math.round((System.nanoTime() - setupStartNanos) / 1_000_000.0);

        long checkStartNanos = System.nanoTime();
        if (batchMode) {
            List<OWLClassAssertionAxiom> assertions = new ArrayList<>();
            for (AssertionCheck check : checks) {
                assertions.add(buildClassAssertion(dataFactory, check));
            }
            boolean consistent = isConsistentWithAssertions(reasonerName, baseAxioms, assertions);
            System.out.println("BATCH_CONSISTENT\t" + (consistent ? "true" : "false"));
        } else {
            for (AssertionCheck check : checks) {
                OWLClassAssertionAxiom assertion = buildClassAssertion(dataFactory, check);
                boolean consistent = isConsistentWithAssertions(
                    reasonerName,
                    baseAxioms,
                    List.of(assertion)
                );
                System.out.println(
                    "ASSERTION\t" + check.id + "\t" + (consistent ? "CONSISTENT" : "INCONSISTENT")
                );
            }
        }
        long checkElapsedMillis = Math.round((System.nanoTime() - checkStartNanos) / 1_000_000.0);
        System.out.println("ELAPSED_MS\t" + (setupElapsedMillis + checkElapsedMillis));
        System.out.println("SETUP_MS\t" + setupElapsedMillis);
        System.out.println("POSTPROCESS_MS\t" + checkElapsedMillis);
    }
}
