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
import org.semanticweb.owlapi.model.ClassExpressionType;
import org.semanticweb.owlapi.model.AxiomType;
import org.semanticweb.owlapi.model.OWLClassAssertionAxiom;
import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.formats.OWLXMLDocumentFormat;
import org.semanticweb.owlapi.model.IRI;
import org.semanticweb.owlapi.model.OWLClass;
import org.semanticweb.owlapi.model.OWLClassExpression;
import org.semanticweb.owlapi.model.OWLDataFactory;
import org.semanticweb.owlapi.model.OWLNamedIndividual;
import org.semanticweb.owlapi.model.OWLAxiom;
import org.semanticweb.owlapi.model.OWLDeclarationAxiom;
import org.semanticweb.owlapi.model.OWLEntity;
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

    private static boolean containsNominal(OWLClassExpression expression) {
        for (OWLClassExpression nested : expression.getNestedClassExpressions()) {
            ClassExpressionType type = nested.getClassExpressionType();
            if (type == ClassExpressionType.OBJECT_ONE_OF) {
                return true;
            }
        }
        return false;
    }

    private static boolean requiresAssertionEntailmentFallback(
        OWLOntology ontology,
        OWLClass queryClass
    ) {
        for (var axiom : ontology.getEquivalentClassesAxioms(queryClass)) {
            for (OWLClassExpression expression : axiom.getClassExpressionsMinus(queryClass)) {
                if (containsNominal(expression)) {
                    return true;
                }
            }
        }
        for (var axiom : ontology.getSubClassAxiomsForSubClass(queryClass)) {
            if (containsNominal(axiom.getSuperClass())) {
                return true;
            }
        }
        return false;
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

        if (args.length == 4 && "--check-entailments".equals(args[0])) {
            runEntailmentChecks(args[1], Path.of(args[2]), Path.of(args[3]));
            return;
        }

        if (args.length == 4 && "--check-assertion-batch".equals(args[0])) {
            runConsistencyChecks(args[1], Path.of(args[2]), Path.of(args[3]), true);
            return;
        }

        if (args.length == 4 && "--export-negated-checks".equals(args[0])) {
            exportNegatedCheckOntologies(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]));
            return;
        }

        if (args.length == 3 && "--export-owlxml".equals(args[0])) {
            exportOwlXml(Path.of(args[1]), Path.of(args[2]));
            return;
        }

        if (args.length == 4 && "--split-abox-rdfxml".equals(args[0])) {
            splitAboxRdfXml(Path.of(args[1]), Path.of(args[2]), Path.of(args[3]));
            return;
        }

        if (args.length != 4) {
            System.err.println(
                "Usage: OwlapiOracleRunner <reasoner> <ontology.owl> <targets.tsv> <candidates.txt>\n"
                + "   or: OwlapiOracleRunner --check-assertions <reasoner> <ontology.owl> <checks.tsv>\n"
                + "   or: OwlapiOracleRunner --check-entailments <reasoner> <ontology.owl> <checks.tsv>\n"
                + "   or: OwlapiOracleRunner --check-assertion-batch <reasoner> <ontology.owl> <checks.tsv>\n"
                + "   or: OwlapiOracleRunner --export-negated-checks <ontology.rdf> <output-dir> <checks.tsv>\n"
                + "   or: OwlapiOracleRunner --export-owlxml <ontology.rdf> <output.owl.xml>\n"
                + "   or: OwlapiOracleRunner --split-abox-rdfxml <input.owl> <schema.rdf> <data.rdf>"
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
        OWLDataFactory dataFactory = manager.getOWLDataFactory();
        for (Map.Entry<String, String> entry : targetToQueryClass.entrySet()) {
            String targetIri = entry.getKey();
            String queryClassIri = entry.getValue();
            OWLClass queryClass = dataFactory.getOWLClass(IRI.create(queryClassIri));
            boolean useEntailmentFallback = requiresAssertionEntailmentFallback(ontology, queryClass);
            if (useEntailmentFallback) {
                for (String candidateIri : candidates) {
                    OWLNamedIndividual individual = dataFactory.getOWLNamedIndividual(IRI.create(candidateIri));
                    OWLClassAssertionAxiom assertion = dataFactory.getOWLClassAssertionAxiom(queryClass, individual);
                    if (reasoner.isEntailed(assertion)) {
                        System.out.println("MEMBER\t" + targetIri + "\t" + candidateIri);
                    }
                }
                continue;
            }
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

    private static void splitAboxRdfXml(
        Path inputPath,
        Path schemaPath,
        Path dataPath
    ) throws Exception {
        OWLOntologyManager inputManager = OWLManager.createOWLOntologyManager();
        OWLOntology input = inputManager.loadOntologyFromOntologyDocument(inputPath.toFile());
        OWLOntologyManager outputManager = OWLManager.createOWLOntologyManager();
        OWLOntology schema = outputManager.createOntology();
        OWLOntology data = outputManager.createOntology();

        for (OWLAxiom axiom : input.getAxioms()) {
            boolean abox = axiom.isOfType(AxiomType.ABoxAxiomTypes);
            // A declaration of an individual is the only declaration that
            // establishes an otherwise isolated ABox node (e.g. for a
            // reflexive-property assertion); keep it with the ABox.
            if (axiom instanceof OWLDeclarationAxiom) {
                OWLEntity entity = ((OWLDeclarationAxiom) axiom).getEntity();
                abox = entity.isOWLNamedIndividual();
            }
            outputManager.addAxiom(abox ? data : schema, axiom);
        }
        Files.createDirectories(schemaPath.toAbsolutePath().getParent());
        Files.createDirectories(dataPath.toAbsolutePath().getParent());
        outputManager.saveOntology(schema, new org.semanticweb.owlapi.formats.RDFXMLDocumentFormat(), IRI.create(schemaPath.toUri()));
        outputManager.saveOntology(data, new org.semanticweb.owlapi.formats.RDFXMLDocumentFormat(), IRI.create(dataPath.toUri()));
        System.out.println("SPLIT_OK\t" + input.getAxiomCount() + "\t" + schema.getAxiomCount() + "\t" + data.getAxiomCount());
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

    private static void exportNegatedCheckOntologies(
        Path ontologyPath,
        Path outputDirectory,
        Path checksPath
    ) throws Exception {
        Files.createDirectories(outputDirectory);
        OWLOntologyManager sourceManager = OWLManager.createOWLOntologyManager();
        OWLOntology source = sourceManager.loadOntologyFromOntologyDocument(new File(ontologyPath.toString()));
        Set<OWLAxiom> baseAxioms = new LinkedHashSet<>(source.getAxioms());
        List<AssertionCheck> checks = loadAssertionChecks(checksPath);
        for (AssertionCheck check : checks) {
            OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
            OWLOntology ontology = manager.createOntology(baseAxioms);
            OWLDataFactory dataFactory = manager.getOWLDataFactory();
            OWLNamedIndividual individual = dataFactory.getOWLNamedIndividual(IRI.create(check.individualIri));
            OWLClass targetClass = dataFactory.getOWLClass(IRI.create(check.classIri));
            OWLClassAssertionAxiom negated = dataFactory.getOWLClassAssertionAxiom(
                dataFactory.getOWLObjectComplementOf(targetClass), individual
            );
            manager.addAxiom(ontology, negated);
            Path output = outputDirectory.resolve("check-" + check.id + ".owl.xml");
            manager.saveOntology(ontology, new OWLXMLDocumentFormat(), IRI.create(output.toUri()));
            System.out.println("CHECK_FILE\t" + check.id + "\t" + output);
        }
    }

    private static void exportOwlXml(Path ontologyPath, Path outputPath) throws Exception {
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = manager.loadOntologyFromOntologyDocument(new File(ontologyPath.toString()));
        manager.saveOntology(ontology, new OWLXMLDocumentFormat(), IRI.create(outputPath.toUri()));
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

    private static void runEntailmentChecks(
        String reasonerName,
        Path ontologyPath,
        Path checksPath
    ) throws Exception {
        long setupStartNanos = System.nanoTime();
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology ontology = manager.loadOntologyFromOntologyDocument(new File(ontologyPath.toString()));
        OWLDataFactory dataFactory = manager.getOWLDataFactory();
        List<AssertionCheck> checks = loadAssertionChecks(checksPath);
        OWLReasonerFactory factory = createFactory(reasonerName);
        OWLReasoner reasoner = factory.createReasoner(ontology);
        long setupElapsedMillis = Math.round((System.nanoTime() - setupStartNanos) / 1_000_000.0);

        long entailmentStartNanos = System.nanoTime();
        try {
            reasoner.precomputeInferences(InferenceType.CLASS_HIERARCHY, InferenceType.CLASS_ASSERTIONS);
            for (AssertionCheck check : checks) {
                OWLClassAssertionAxiom assertion = buildClassAssertion(dataFactory, check);
                boolean entailed = reasoner.isEntailed(assertion);
                System.out.println(
                    "ENTAILMENT\t" + check.id + "\t" + (entailed ? "ENTAILED" : "NOT_ENTAILED")
                );
            }
        } finally {
            reasoner.dispose();
        }
        long entailmentElapsedMillis = Math.round((System.nanoTime() - entailmentStartNanos) / 1_000_000.0);
        System.out.println("ELAPSED_MS\t" + (setupElapsedMillis + entailmentElapsedMillis));
        System.out.println("SETUP_MS\t" + setupElapsedMillis);
        System.out.println("POSTPROCESS_MS\t" + entailmentElapsedMillis);
    }
}
